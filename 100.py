import streamlit as st
from streamlit_extras.metric_cards import style_metric_cards
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance
import numpy as np
import pandas as pd
from skimage.morphology import skeletonize, remove_small_objects
from scipy.ndimage import distance_transform_edt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

MODEL_PATH = "final_attention_unet.pth"
IMG_SIZE = (256, 256)
THRESHOLD_DEFAULT = 0.5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

feature_names = [
    "1. Vessel Density (Predicted)",
    "2. Thin Vessel Ratio",
    "3. Thick Vessel Ratio",
    "4. Branching Points (approx)",
    "5. Mean Vessel Width",
    "6. Std Vessel Width",
    "7. Vessel Tortuosity Proxy",
    "8. Fractal Dimension Proxy",
    "9. Central Vessel Density",
    "10. Peripheral Vessel Density"
]


# === Model Architecture (same as before) ===
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class Up(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, bilinear=True, dropout=0.0):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels, 2, stride=2)
        self.attention = AttentionBlock(F_g=in_channels, F_l=skip_channels, F_int=skip_channels // 2)
        self.conv = DoubleConv(in_channels + skip_channels, out_channels, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            diff_y = skip.shape[2] - x.shape[2]
            diff_x = skip.shape[3] - x.shape[3]
            x = nn.functional.pad(x, [0, diff_x, 0, diff_y])
        skip = self.attention(g=x, x=skip)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x)


class AttentionUNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, bilinear=True, dropout=0.1):
        super().__init__()
        self.inc = DoubleConv(n_channels, 64, dropout)
        self.down1 = Down(64, 128, dropout)
        self.down2 = Down(128, 256, dropout)
        self.down3 = Down(256, 512, dropout)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor, dropout)
        self.up1 = Up(1024 // factor, 512, 512 // factor, bilinear, dropout)
        self.up2 = Up(512 // factor, 256, 256 // factor, bilinear, dropout)
        self.up3 = Up(256 // factor, 128, 128 // factor, bilinear, dropout)
        self.up4 = Up(128 // factor, 64, 64, bilinear, dropout)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


# === Transforms and Model Loading ===
image_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


@st.cache_resource
def load_model():
    model = AttentionUNet(n_channels=3, n_classes=1, bilinear=True, dropout=0.1).to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_mask(model, pil_img, threshold=0.5):
    model.eval()
    with torch.no_grad():
        tensor = image_transform(pil_img).unsqueeze(0).to(device)
        logits = model(tensor)
        prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        mask_bin = (prob > threshold).astype(np.uint8)
    return prob, mask_bin


# === Enhanced Feature Computation ===
def compute_vessel_features(pred_binary):
    pred_binary = pred_binary.astype(np.uint8)
    h, w = pred_binary.shape
    vessel_density = np.mean(pred_binary)

    # Skeletonization
    skeleton = skeletonize(pred_binary > 0)

    # Vessel width analysis
    dist = distance_transform_edt(pred_binary)
    widths = dist[skeleton > 0]

    if widths.size == 0:
        mean_width = std_width = thin_ratio = thick_ratio = 0.0
    else:
        mean_width = np.mean(widths) * 2.0
        std_width = np.std(widths) * 2.0
        thin_ratio = float(np.mean(widths <= 2))
        thick_ratio = float(np.mean(widths >= 5))

    # Branching analysis
    skeleton_clean = remove_small_objects(skeleton, min_size=10)
    num_endpoints = num_junctions = 0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if skeleton_clean[y, x]:
                neighbors = skeleton_clean[y - 1:y + 2, x - 1:x + 2]
                count = int(np.sum(neighbors) - 1)
                if count == 1:
                    num_endpoints += 1
                elif count >= 3:
                    num_junctions += 1
    branching_points = num_endpoints + num_junctions

    # Tortuosity
    if np.sum(skeleton) > 0:
        coords = np.argwhere(skeleton)
        total_length = float(np.sum(skeleton))
        tortuosity = total_length / (np.linalg.norm(coords[0] - coords[-1]) + 1e-6) if coords.shape[0] > 1 else 1.0
    else:
        tortuosity = 1.0

    # Fractal dimension
    sizes = np.array([2, 4, 8, 16, 32, 64])
    sizes = sizes[sizes <= min(h, w)]
    counts = []
    for s in sizes:
        num_boxes = sum(
            1 for yy in range(0, h, s) for xx in range(0, w, s) if np.sum(pred_binary[yy:yy + s, xx:xx + s]) > 0)
        counts.append(num_boxes)
    counts = np.array(counts)
    valid = counts > 0
    fractal_proxy = -np.polyfit(np.log(1.0 / sizes[valid]), np.log(counts[valid]), 1)[0] if np.sum(valid) > 1 else 1.0

    # Regional analysis
    center = pred_binary[h // 4:3 * h // 4, w // 4:3 * w // 4]
    periphery = pred_binary.copy()
    periphery[h // 4:3 * h // 4, w // 4:3 * w // 4] = 0
    central_density = float(np.mean(center)) if center.size > 0 else 0.0
    peripheral_density = float(np.mean(periphery)) if periphery.size > 0 else 0.0

    return [vessel_density, thin_ratio, thick_ratio, branching_points, mean_width, std_width,
            tortuosity, fractal_proxy, central_density, peripheral_density]


# === Enhanced Clinical Interpretation ===
def generate_clinical_interpretation(features, image_quality=None):
    vd, thin, thick, branches, mean_w, std_w, tort, frac, central, peri = features

    findings = []
    severity = "Normal"
    recommendations = []

    # Vessel Density Analysis
    if vd < 0.05:
        findings.append("Significantly reduced overall vessel density")
        severity = "Mild Abnormality"
    elif vd < 0.08:
        findings.append("Moderately reduced vessel density")
        severity = "Borderline"
    elif vd > 0.20:
        findings.append("Increased vessel density (possible proliferative changes)")
        severity = "Moderate Abnormality"

    # Regional Distribution
    if central < peri * 0.5:
        findings.append("Marked peripheral dominance with central rarefaction")
        severity = "Moderate Abnormality" if severity == "Normal" else severity
    elif central > peri * 1.5:
        findings.append("Increased central vessel density relative to periphery")

    # Vessel Width Analysis
    if mean_w < 1.5:
        findings.append("Predominantly thin vessels (microvascular pattern)")
    elif mean_w > 4.0:
        findings.append("Widened vessels (possible hypertensive changes)")
        severity = "Mild Abnormality" if severity == "Normal" else severity

    # Tortuosity Analysis
    if tort > 2.0:
        findings.append("Increased vessel tortuosity")
        severity = "Moderate Abnormality" if severity == "Normal" else severity
        recommendations.append("Consider systemic hypertension evaluation")
    elif tort > 1.5:
        findings.append("Mildly increased tortuosity")

    # Branching Pattern
    if branches > 400:
        findings.append("Complex branching pattern (increased ramification)")
        recommendations.append("Consider diabetic retinopathy screening")
    elif branches < 100:
        findings.append("Reduced branching (possible ischemic changes)")
        severity = "Moderate Abnormality" if severity == "Normal" else severity

    # Fractal Dimension
    if frac > 1.8:
        findings.append("Increased complexity of vascular network")
    elif frac < 1.3:
        findings.append("Reduced vascular complexity")
        recommendations.append("Consider evaluation for vascular insufficiency")

    # Generate comprehensive recommendations
    if severity == "Normal":
        recommendations.append("Routine follow-up as per standard screening guidelines")
        followup = "12-24 months"
    elif severity == "Borderline":
        recommendations.append("Repeat imaging in 6-12 months")
        recommendations.append("Consider basic vascular risk factor assessment")
        followup = "6-12 months"
    elif severity == "Mild Abnormality":
        recommendations.append("Comprehensive ophthalmological examination")
        recommendations.append("Systemic blood pressure and glucose screening")
        followup = "3-6 months"
    else:  # Moderate/Severe
        recommendations.append("Urgent ophthalmology referral")
        recommendations.append("Complete systemic evaluation (HTN, DM, cardiovascular)")
        recommendations.append("Consider OCT angiography for detailed assessment")
        followup = "1-3 months"

    # Differential considerations
    differentials = []
    if vd < 0.08 and branches < 150:
        differentials.append("Vascular insufficiency / Ischemic retinopathy")
    if tort > 1.8 and mean_w > 3.5:
        differentials.append("Hypertensive retinopathy")
    if vd > 0.15 and branches > 350:
        differentials.append("Proliferative retinopathy / Vasoproliferative disorders")
    if central < peri * 0.4:
        differentials.append("Central retinal vein occlusion / Macular ischemia")

    return {
        "severity": severity,
        "findings": findings,
        "recommendations": recommendations,
        "differentials": differentials,
        "followup": followup,
        "image_quality": image_quality
    }


# === Visualization Functions ===
def create_vessel_width_histogram(widths):
    fig = go.Figure()
    if len(widths) > 0:
        fig.add_trace(go.Histogram(x=widths, nbinsx=20, name="Vessel Width Distribution",
                                   marker_color='#0d9488', opacity=0.7))
        fig.update_layout(
            title="Vessel Width Distribution",
            xaxis_title="Width (pixels)",
            yaxis_title="Frequency",
            template="plotly_white",
            height=300
        )
    return fig


def create_feature_radar_chart(features):
    categories = ['Density', 'Thin Ratio', 'Thick Ratio', 'Branching',
                  'Tortuosity', 'Complexity', 'Central', 'Peripheral']

    # Normalized values for radar chart
    norm_values = [
        min(features[0] * 10, 1.0),  # Density
        min(features[1] * 2, 1.0),  # Thin ratio
        min(features[2] * 3, 1.0),  # Thick ratio
        min(features[3] / 500, 1.0),  # Branching
        min(features[6] / 2, 1.0),  # Tortuosity
        min(features[7] / 2, 1.0),  # Fractal/Complexity
        min(features[8] * 20, 1.0),  # Central
        min(features[9] * 20, 1.0)  # Peripheral
    ]

    fig = go.Figure(data=go.Scatterpolar(
        r=norm_values,
        theta=categories,
        fill='toself',
        fillcolor='rgba(13, 148, 136, 0.3)',
        line_color='#0d9488',
        name="Current Scan"
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=False,
        height=350
    )
    return fig


# === Professional UI ===
st.set_page_config(page_title="RetinaVessel Pro", page_icon="👁️", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * {
        font-family: 'Inter', sans-serif;
    }

    .main > div { padding-top: 1rem; }

    .header-gradient {
        background: linear-gradient(135deg, #0d9488 0%, #115e59 50%, #134e4a 100%);
        padding: 2.5rem 2rem;
        border-radius: 1.2rem;
        color: white;
        box-shadow: 0 12px 32px rgba(13, 148, 136, 0.2);
        margin-bottom: 2rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .header-gradient::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 1px, transparent 1px);
        background-size: 20px 20px;
        opacity: 0.1;
        animation: float 20s linear infinite;
    }

    .header-title {
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(to right, #ffffff, #e0f2fe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .header-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
        max-width: 800px;
        margin: 0 auto;
        font-weight: 300;
    }

    .controls-card {
        background: white;
        padding: 1.8rem;
        border-radius: 1rem;
        box-shadow: 0 6px 20px rgba(0,0,0,0.08);
        margin-bottom: 2rem;
        border: 1px solid #e2e8f0;
        transition: all 0.3s ease;
    }
    .controls-card:hover {
        box-shadow: 0 8px 25px rgba(0,0,0,0.12);
    }

    .metric-card {
        background: white !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 1rem !important;
        padding: 1.2rem !important;
        transition: all 0.3s ease !important;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 25px rgba(13, 148, 136, 0.15) !important;
        border-color: #0d9488 !important;
    }

    .tab-button {
        background: linear-gradient(135deg, #0d9488, #115e59) !important;
        color: white !important;
        border-radius: 0.8rem !important;
        padding: 0.8rem 2rem !important;
        font-weight: 600 !important;
        border: none !important;
        margin: 0.3rem;
        transition: all 0.3s ease !important;
    }
    .tab-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(13, 148, 136, 0.3) !important;
    }

    .disclaimer-box {
        background: linear-gradient(135deg, #fffbeb, #fef3c7);
        border-left: 4px solid #f59e0b;
        padding: 1.2rem;
        border-radius: 0.8rem;
        margin: 1.5rem 0;
        font-size: 0.95rem;
        box-shadow: 0 4px 12px rgba(245, 158, 11, 0.1);
    }

    .finding-card {
        background: white;
        border-radius: 0.8rem;
        padding: 1.2rem;
        margin: 0.8rem 0;
        border-left: 4px solid;
        box-shadow: 0 3px 10px rgba(0,0,0,0.05);
    }

    .severity-normal { border-left-color: #10b981; }
    .severity-borderline { border-left-color: #f59e0b; }
    .severity-mild { border-left-color: #ef4444; }
    .severity-moderate { border-left-color: #dc2626; }

    .upload-area {
        border: 3px dashed #cbd5e1;
        border-radius: 1rem;
        padding: 3rem;
        text-align: center;
        background: #f8fafc;
        transition: all 0.3s ease;
        margin: 2rem 0;
    }
    .upload-area:hover {
        border-color: #0d9488;
        background: #f0f9ff;
    }

    .stProgress > div > div {
        background: linear-gradient(90deg, #0d9488, #115e59);
    }

    @keyframes float {
        0% { transform: translate(0, 0) rotate(0deg); }
        100% { transform: translate(20px, 20px) rotate(360deg); }
    }
</style>
""", unsafe_allow_html=True)

# === Header ===
st.markdown("""
<div class="header-gradient">
    <div class="header-title">👁️ RetinaVessel Pro</div>
    <div class="header-subtitle">
        Advanced AI-Powered Retinal Vessel Analysis System<br>
        Research-Grade Quantitative Morphology Assessment
    </div>
</div>
""", unsafe_allow_html=True)

# === Sidebar for Controls ===
with st.sidebar:
    st.markdown("### ⚙️ Analysis Settings")

    threshold = st.slider(
        "Segmentation Threshold",
        min_value=0.1,
        max_value=0.9,
        value=THRESHOLD_DEFAULT,
        step=0.05,
        help="Adjust sensitivity for vessel detection"
    )

    st.markdown("---")
    st.markdown("### 📊 Quality Control")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Device", device.type.upper())
    with col2:
        st.metric("Model", "Attention U-Net")

    st.markdown("---")
    st.markdown("#### 📚 Quick Guide")
    st.info("""
    **Optimal Settings:**
    - Clear images: 0.4-0.6
    - Noisy images: 0.6-0.7
    - Low contrast: 0.3-0.5
    """)

    st.markdown("---")
    st.markdown("#### ⚠️ Important Note")
    st.warning("""
    This tool is for **research use only**. 
    Not for clinical diagnosis.
    """)

# === Main Content ===
uploaded_file = st.file_uploader(
    "📤 Upload Retinal Fundus Image (PNG, JPG, JPEG)",
    type=["png", "jpg", "jpeg"],
    label_visibility="collapsed"
)

if uploaded_file is not None:
    with st.spinner("Processing image..."):
        # Load and process image
        pil_img = Image.open(uploaded_file).convert("RGB")
        model = load_model()
        prob, mask_bin = predict_mask(model, pil_img, threshold=threshold)

        # Calculate features
        features = compute_vessel_features(mask_bin)

        # Generate clinical interpretation
        clinical_data = generate_clinical_interpretation(features)

        # Create visualizations
        mask_vis = Image.fromarray((mask_bin * 255).astype(np.uint8))
        resized = pil_img.resize(IMG_SIZE)
        overlay_array = np.array(resized)
        overlay_array[mask_bin == 1] = [220, 60, 60]
        overlay = Image.fromarray(overlay_array)

        # Get vessel widths for histogram
        dist = distance_transform_edt(mask_bin)
        skeleton = skeletonize(mask_bin > 0)
        widths = dist[skeleton > 0]

        # Tabs
        tab1, tab2, tab3, tab4 = st.tabs(
            ["📸 Visual Analysis", "📊 Quantitative Metrics", "🩺 Clinical Interpretation", "📈 Advanced Analysis"])

        with tab1:
            st.markdown("### Image Analysis Results")

            cols = st.columns([2, 1])
            with cols[0]:
                st.image(pil_img, caption="Original Fundus Image", use_container_width=True)
            with cols[1]:
                st.image(mask_vis, caption=f"Vessel Segmentation (Threshold: {threshold})", use_container_width=True)

            st.image(overlay, caption="Vessel Overlay", use_container_width=True)

            # Image quality assessment
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Image Resolution", f"{pil_img.size[0]}×{pil_img.size[1]}")
            with col2:
                st.metric("Processed Size", f"{IMG_SIZE[0]}×{IMG_SIZE[1]}")
            with col3:
                brightness = ImageEnhance.Brightness(pil_img).enhance(1.0)
                contrast = ImageEnhance.Contrast(pil_img).enhance(1.0)
                quality = "Good" if pil_img.size[0] > 512 else "Adequate"
                st.metric("Quality Assessment", quality)

        with tab2:
            st.markdown("### Quantitative Vessel Morphology")

            # Key metrics in cards
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Vessel Density", f"{features[0]:.3f}",
                          delta="Normal" if 0.08 <= features[0] <= 0.15 else "Check")
            with col2:
                st.metric("Mean Width", f"{features[4]:.2f} px",
                          delta="Normal" if 2.0 <= features[4] <= 3.5 else "Note")
            with col3:
                st.metric("Tortuosity", f"{features[6]:.3f}",
                          delta="Normal" if features[6] <= 1.5 else "Elevated")
            with col4:
                st.metric("Branching Points", f"{int(features[3])}",
                          delta="Normal" if 150 <= features[3] <= 350 else "Check")

            style_metric_cards(
                background_color="#ffffff",
                border_left_color="#0d9488",
                border_color="#e2e8f0",
                box_shadow=True
            )

            st.markdown("---")

            # Detailed feature table
            df = pd.DataFrame({
                "Feature": feature_names,
                "Value": [f"{v:.4f}" for v in features],
                "Interpretation": [
                    "Low" if features[0] < 0.08 else "High" if features[0] > 0.15 else "Normal",
                    "Thin-dominant" if features[1] > 0.7 else "Mixed" if features[1] > 0.3 else "Thick-dominant",
                    "Thick-dominant" if features[2] > 0.3 else "Normal",
                    "Complex" if features[3] > 400 else "Simple" if features[3] < 100 else "Normal",
                    "Narrow" if features[4] < 1.5 else "Wide" if features[4] > 4 else "Normal",
                    "High variation" if features[5] > 1.5 else "Low variation",
                    "Tortuous" if features[6] > 1.8 else "Normal",
                    "Complex" if features[7] > 1.6 else "Simple" if features[7] < 1.2 else "Normal",
                    "Low" if features[8] < 0.04 else "High" if features[8] > 0.12 else "Normal",
                    "Low" if features[9] < 0.02 else "High" if features[9] > 0.08 else "Normal"
                ]
            })

            st.dataframe(df, use_container_width=True, hide_index=True)

            # Download button
            csv = df.to_csv(index=False).encode()
            st.download_button("📥 Download Full Report (CSV)", csv,
                               f"retinal_analysis_{threshold}.csv", "text/csv",
                               use_container_width=True)

        with tab3:
            st.markdown("### Clinical Interpretation & Recommendations")

            # Disclaimer
            st.markdown("""
            <div class="disclaimer-box">
            <strong>⚠️ RESEARCH USE ONLY - NOT FOR CLINICAL DECISION MAKING</strong><br>
            This analysis provides research-grade morphological assessment. All interpretations are based on 
            computational analysis and should be validated by qualified healthcare professionals.
            </div>
            """, unsafe_allow_html=True)

            # Severity indicator
            severity_color = {
                "Normal": "severity-normal",
                "Borderline": "severity-borderline",
                "Mild Abnormality": "severity-mild",
                "Moderate Abnormality": "severity-moderate"
            }.get(clinical_data["severity"], "severity-normal")

            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown(f"#### Overall Assessment")
                st.markdown(f"""
                <div class="finding-card {severity_color}">
                    <strong>Severity:</strong> {clinical_data["severity"]}<br>
                    <strong>Recommended Follow-up:</strong> {clinical_data["followup"]}
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.metric("Risk Level", clinical_data["severity"])

            # Findings
            if clinical_data["findings"]:
                st.markdown("#### Key Findings")
                for finding in clinical_data["findings"]:
                    st.markdown(f"""
                    <div class="finding-card severity-borderline">
                        • {finding}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.success("✓ No significant morphological abnormalities detected.")

            # Recommendations
            st.markdown("#### Recommendations")
            for rec in clinical_data["recommendations"]:
                st.info(f"• {rec}")

            # Differential considerations
            if clinical_data["differentials"]:
                st.markdown("#### Potential Differential Considerations")
                for diff in clinical_data["differentials"]:
                    st.warning(f"• {diff}")

        with tab4:
            st.markdown("### Advanced Morphological Analysis")

            col1, col2 = st.columns(2)

            with col1:
                # Vessel width distribution
                if len(widths) > 0:
                    fig_hist = create_vessel_width_histogram(widths)
                    st.plotly_chart(fig_hist, use_container_width=True)
                else:
                    st.info("No vessels detected for width analysis")

            with col2:
                # Radar chart
                fig_radar = create_feature_radar_chart(features)
                st.plotly_chart(fig_radar, use_container_width=True)

            # Regional analysis
            st.markdown("#### Regional Distribution Analysis")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Central Density", f"{features[8]:.4f}")
            with col2:
                st.metric("Peripheral Density", f"{features[9]:.4f}")
            with col3:
                ratio = features[8] / features[9] if features[9] > 0 else 0
                st.metric("C:P Ratio", f"{ratio:.2f}")

            # Network complexity
            st.markdown("#### Network Complexity Metrics")
            complexity_score = (features[3] * 0.3 + features[7] * 0.4 + features[6] * 0.3) / 3
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Complexity Score", f"{complexity_score:.3f}")
            with col2:
                st.metric("Fractal Dimension", f"{features[7]:.3f}")
            with col3:
                st.metric("Vessel Heterogeneity", f"{features[5]:.3f}")

else:
    # Upload prompt
    st.markdown("""
    <div class="upload-area">
        <h3 style="color: #475569; margin-bottom: 1rem;">📤 Upload Retinal Image</h3>
        <p style="color: #64748b; margin-bottom: 2rem;">
            Drag and drop or click to upload a retinal fundus image<br>
            Supported formats: PNG, JPG, JPEG
        </p>
        <div style="color: #94a3b8; font-size: 0.9rem;">
            <strong>For best results:</strong><br>
            • Use macula- or disc-centered images<br>
            • Ensure good focus and illumination<br>
            • Minimum resolution: 512×512 pixels
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Example section
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 🔍 What We Analyze")
        st.markdown("""
        - Vessel density & distribution
        - Width variations
        - Tortuosity patterns
        - Branching complexity
        - Regional differences
        """)
    with col2:
        st.markdown("#### 🎯 Clinical Relevance")
        st.markdown("""
        - Diabetic retinopathy screening
        - Hypertensive changes
        - Vascular occlusions
        - Age-related changes
        - Research applications
        """)
    with col3:
        st.markdown("#### 📈 Output Includes")
        st.markdown("""
        - Quantitative metrics
        - Visual segmentations
        - Morphological analysis
        - Research interpretation
        - Downloadable reports
        """)