
import streamlit as st
from PIL import Image
import numpy as np 
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from utils.classes import u_net
from utils.helper import test_transformer

device = 'cuda' if torch.cuda.is_available() else 'cpu'
u_net = u_net.to(device)

checkpoint = torch.load("models/best_model_weights.pth", map_location=torch.device(device))
u_net.load_state_dict(checkpoint)
u_net.eval()

class_names = {
    0: "unlabeled", 1: "paved-area", 2: "dirt", 3: "grass", 4: "gravel",
    5: "water", 6: "rocks", 7: "pool", 8: "vegetation", 9: "roof",
    10: "wall", 11: "window", 12: "door", 13: "fence", 14: "fence-pole",
    15: "person", 16: "dog", 17: "car", 18: "bicycle", 19: "tree"
}

# Page Config
st.set_page_config(
    page_title="Sky-Safe",
    page_icon="🚁",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding-top: 1rem;
    }

    .title {
        text-align: center;
        font-size: 3rem;
        font-weight: bold;
        color: #4CAF50;
    }

    .subtitle {
        text-align: center;
        font-size: 1.1rem;
        color: gray;
        margin-bottom: 2rem;
    }

    .metric-box {
        background-color: #1E1E1E;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="title">🚁 Sky-Safe</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-Powered Safe Landing Zone Segmentation</div>',
    unsafe_allow_html=True
)



# Upload Section
uploaded_file = st.file_uploader(
    "Upload Drone Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)
   
    img = test_transformer(image).unsqueeze(0).to(device)
    with torch.no_grad():
        y_pred = u_net(img)
    pred_mask = torch.argmax(y_pred, dim=1).squeeze().cpu().numpy()

    # generate 20 distinct colors
    np.random.seed(42)  # keep colors consistent
    colors = np.random.randint(0, 255, (20, 3), dtype=np.uint8)
    

    # Get original dimensions
    orig_w, orig_h = image.size

    # Convert predicted mask to Image and resize to original
    # Use Nearest Neighbor to ensure class indices remain integers
    mask_image = Image.fromarray(pred_mask.astype(np.uint8))
    mask_resized = mask_image.resize((orig_w, orig_h), resample=Image.NEAREST)

    # Convert back to numpy and apply colors
    pred_mask_resized = np.array(mask_resized)
    color_mask = colors[pred_mask_resized]

    class_ids = sorted(np.unique(pred_mask_resized))

    legend_patches = [
        mpatches.Patch(color=colors[i] / 255, label=f"Class {i}")
        for i in class_ids
    ]

    # col1, col2 = st.columns(2)
    col1, col2, col3 = st.columns([3, 3, 1])  # 👈 control widths here

    with col1:
        st.subheader("Input Image")
        fig1, ax1 = plt.subplots(figsize=(6, 6))
        ax1.imshow(image)
        ax1.axis("off")  # hide axes
        # ax1.set_aspect("equal")
        st.pyplot(fig1, use_container_width=True) 

    with col2:
        st.subheader("Segmentation Result")
        fig0, ax0 = plt.subplots(figsize=(6, 6))
        ax0.imshow(color_mask)
        ax0.axis("off")  
        st.pyplot(fig0, use_container_width=True) 
    with col3:
        st.subheader(f"{len(class_ids)} classes", ) 
        st.container(height=1, border=False) 
        for i in sorted(np.unique(pred_mask_resized)):
            name = class_names.get(i, f"Class {i}")
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; height:18px">
                    <div style="
                        width:12px;
                        height:12px;
                        background-color: rgb({colors[i][0]},{colors[i][1]},{colors[i][2]});
                        margin-right:8px;
                        border-radius:3px;
                    "></div>
                     {name}
                </div>
                """,
                unsafe_allow_html=True
            )

