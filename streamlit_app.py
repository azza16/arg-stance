# app.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import PyTorchModelHubMixin, hf_hub_download

import streamlit as st
import altair as alt
import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from sentence_transformers import SentenceTransformer, util

import re

class MoELayer(nn.Module):
    def __init__(self, input_dim, num_experts, top_k=2):
        super(MoELayer, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        # Define experts as independent feed-forward layers
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.ReLU(),
            nn.Linear(input_dim * 2, input_dim)
        ) for _ in range(num_experts)])

        self.gating_network = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        gate_logits = self.gating_network(x)
        gate_probs = F.softmax(gate_logits, dim=-1)

        # Get top-k experts for each input
        topk_vals, topk_indices = torch.topk(gate_probs, self.top_k, dim=-1)

        # Compute contributions from top-k experts
        output = torch.zeros_like(x)
        for i in range(self.top_k):
            expert_idx = topk_indices[:, i]
            expert_weight = topk_vals[:, i].unsqueeze(-1)

            expert_outputs = torch.stack([self.experts[j](x[b]) for b, j in enumerate(expert_idx)], dim=0)
            
            output += expert_weight * expert_outputs

        return output

class SentenceClassificationMoeMTLModel(
    nn.Module,
    PyTorchModelHubMixin, 
):
    def __init__(self) -> None:
        super(SentenceClassificationMoeMTLModel, self).__init__()
        self.base_model = AutoModel.from_pretrained("answerdotai/ModernBERT-large")

        self.moe_layer = MoELayer(input_dim=self.base_model.config.hidden_size, num_experts=8, top_k=2)

        self.task_1_classifier = nn.Sequential(
            nn.Linear(in_features=self.base_model.config.hidden_size, out_features=768, bias=False),
            nn.GELU(),
            nn.LayerNorm(768, eps=1e-05, elementwise_affine=True),
            nn.Linear(768, 2)
        )

        self.task_2_classifier = nn.Sequential(
            nn.Linear(in_features=self.base_model.config.hidden_size, out_features=768, bias=False),
            nn.GELU(),
            nn.LayerNorm(768, eps=1e-05, elementwise_affine=True),
            nn.Linear(768, 2),
        )

    def forward(self, task, input_ids, attention_mask):
        x = self.base_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls_r = x[:, 0]

        x = self.moe_layer(x[:, 0])

        if task == "arg":
            x = self.task_1_classifier(x)
        elif task == "stance":
            x = self.task_2_classifier(x)
        
        return x, cls_r

class DualEncoderThesisModel(nn.Module, PyTorchModelHubMixin):
    def __init__(self) -> None:
        super(DualEncoderThesisModel, self).__init__()
        self.encoder = AutoModel.from_pretrained("answerdotai/ModernBERT-base")

    def forward(self, input_ids_a, attention_mask_a, input_ids_b, attention_mask_b):
        # Encode arguments
        output_a = self.encoder(input_ids=input_ids_a, attention_mask=attention_mask_a).last_hidden_state
        emb_a = output_a[:, 0]

        # Encode theses
        output_b = self.encoder(input_ids=input_ids_b, attention_mask=attention_mask_b).last_hidden_state
        emb_b = output_b[:, 0]

        return emb_a, emb_b

def remove_special_characters(text, remove_digits=False):
    pattern = r'[^a-zA-z0-9\s]' if not remove_digits else r'[^a-zA-z\s]'
    text = re.sub(pattern, '', text)
    return text

def similarity_color(score):
    if score >= 0.8:
        return "green"
    elif score >= 0.6:
        return "orange"
    else:
        return "red"

stance_colors = {"pro": "#2ecc71", "con": "#e74c3c"}

# ========================
# 1. Page Config
# ========================
st.set_page_config(
    page_title="Computational Argumentation Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🗣️ Computational Argumentation Dashboard")
st.markdown("### Explore argument classification & stance detection interactively")

# ========================
# 2. Load Models & Data
# ========================
@st.cache_resource
def load_models_and_embeddings(device):
    # --- Common backbone settings ---
    model_name = "ag-charalampous/argument-same-side-stance-classification"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model1 = SentenceClassificationMoeMTLModel.from_pretrained(model_name)
    model1.eval()

    # --- Load Model 2 ---
    model_name_2 = "ag-charalampous/target-identification"

    model2 = DualEncoderThesisModel.from_pretrained(model_name_2)
    model2.eval()
    

    # --- Load embeddings + metadata ---
    embeddings_path = hf_hub_download(
        repo_id="ag-charalampous/target-identification",
        filename="retrieval_data_random_negatives_10_train_data.pkl"
    )
    with open(embeddings_path, "rb") as f:
        embeddings_metadata = pickle.load(f)

    topic_model = SentenceTransformer('all-MiniLM-L6-v2')

    return model1, model2, embeddings_metadata, tokenizer, topic_model

device = "cuda:0"
# Load once, cached
model1, model2, embeddings_metadata, tokenizer, topic_model = load_models_and_embeddings(device)

# ========================
# 3. Sidebar Controls
# ========================
st.sidebar.header("⚙️ Settings")

# input_mode = st.sidebar.radio("Select input mode", ["Single Comment", "Batch Upload"])
input_mode = "Single Comment"
top_k = st.sidebar.slider("Top-k theses retrieval", min_value=1, max_value=10, value=3, step=1)
num_args = st.sidebar.slider("Arguments per thesis", min_value=1, max_value=20, value=5, step=1)
top_level_only = st.sidebar.toggle('Top level comments only', value=True)
manual_thesis = st.sidebar.checkbox("Manually provide thesis")

manual_thesis_text = None
if manual_thesis:
    manual_thesis_text = st.sidebar.text_area("Enter thesis text", "")

# ========================
# 4. Inference Functions
# ========================
@torch.no_grad()
def classify_argumentative(text):
    model1.eval()
    enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=1024).to(device)
    preds_argument = model1(task='arg', **enc)

    preds_i = preds_argument.argmax(dim=-1).cpu().numpy().item()
    label = 'Non-argumentative' if preds_i == 0 else 'Argumentative'
    confidence = preds_argument.softmax(dim=-1).squeeze()[preds_i].cpu().numpy().item()
    return label, confidence

@torch.no_grad()
def retrieve_theses(comment_text, top_k=5):
    stored_embeddings = embeddings_metadata["embeddings"]
    metadata = embeddings_metadata["metadata"]

    model2.eval()
    
    enc = model2.tokenizer(comment_text, return_tensors='pt', truncation=True, padding='max_length', max_length=1024).to(device)
    query_embedding = model2.encoder(**enc).last_hidden_state[:, 0].cpu().numpy()

    # Compute cosine similarity
    sims = cosine_similarity(query_embedding, stored_embeddings)[0]
    top_indices = np.argsort(sims)[::-1][:top_k]

    results = []
    for idx in top_indices:
        arguments = metadata[idx]['arguments']
        if top_level_only:
            arguments = [arg for arg in arguments if arg['target_type'] == 'thesis']

        results.append({
            "thesis": metadata[idx]["thesis"],
            "debate_title": metadata[idx]["debate_title"],
            "similarity": sims[idx],
            "arguments": arguments[:num_args]
        })

    return results

class StanceDataset(torch.utils.data.Dataset):
    def __init__(self, encodings):
        self.encodings = encodings
    def __len__(self):
        return self.encodings["input_ids"].shape[0]
    def __getitem__(self, idx):
        return {key: val[idx] for key, val in self.encodings.items()}
    
@torch.no_grad()
def classify_stance(text, thesis):
    model1.eval()

    args = []
    all_texts = [(text, sibling['fulltext']) for sibling in thesis['arguments']]

    # Tokenize everything at once
    encodings = tokenizer(
        all_texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    dataset = StanceDataset(encodings)

    loader = torch.utils.data.DataLoader(dataset, batch_size=16)

    all_preds = []
    all_probas = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model1(task='stance', **batch)
            preds = torch.argmax(outputs, dim=-1)
            probas = torch.softmax(outputs, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            
            k = torch.gather(probas, 1, preds.unsqueeze(1)).squeeze().cpu().tolist()
            if isinstance(k, float):
                k = [k]

            all_probas.extend(k)

    for sibling_idx, sibling in enumerate(thesis['arguments']):
        
        pred = all_preds[sibling_idx]
        proba = all_probas[sibling_idx]

        stance_wrt_sibling = 'Same-side' if pred == 0 else 'Opposing-side'
        sibling_stance = sibling['stance']
        if stance_wrt_sibling == 'Same-side':
            stance_wrt_thesis = sibling_stance
        else:
            stance_wrt_thesis = 'pro' if sibling_stance == 'con' else 'con'
        
        is_reply = 'No'
        if sibling['target_type'] == 'argument':
            is_reply = 'Yes'
            if sibling['target_stance'] == "con":
                if sibling_stance == 'pro':
                    stance_wrt_thesis = 'con' if stance_wrt_sibling == 'Same-side' else 'pro'
                else:
                    stance_wrt_thesis = 'pro' if stance_wrt_sibling == 'Same-side' else 'con'
                    sibling_stance = 'con' if sibling_stance == 'pro' else 'con'


        args.append({
            'text': text,
            'sibling': sibling['fulltext'],
            'thesis': thesis['thesis'],
            'debate': thesis['debate_title'],
            'sibling_stance': sibling_stance,
            'stance_wrt_sibling': stance_wrt_sibling,
            'stance_wrt_thesis': stance_wrt_thesis,
            'is_reply': is_reply,
            'topics': sibling['topics'],
            'confidence': proba
        })
   
    return args

def get_overall_topic_embedding(all_stance_results, level=0):
    # Extract topics at the chosen level, filter out if topic list too short
    topics = []
    for stance_result in all_stance_results.values():
        for arg in stance_result:
            topics.append(arg['topics'][-1])

    # Unique topics and their embeddings
    unique_topics = list(set(topics))
    topic_embeddings = topic_model.encode(unique_topics, convert_to_tensor=True)
    
    # Compute centroid embedding
    centroid = topic_embeddings.mean(dim=0)
    
    # Compute cosine similarity between centroid and each topic
    similarities = util.cos_sim(centroid, topic_embeddings)[0]
    
    # Get index of the topic closest to centroid
    best_idx = similarities.argmax().item()
    
    # Return the most representative topic
    return unique_topics[best_idx]

# Helper: bubble HTML
def render_argument_bubble(text, sibling_stance, stance_sibling, 
                           stance_thesis, confidence, is_reply, stance_color):
    bubble_bg = "#eaf7ea" if stance_color == "pro" else "#fdeaea"
    bubble_border = "#6cc96c" if stance_color == "pro" else "#e57373"

    return f"""
    <div style="margin-bottom:15px;">
        <div style="
            display:inline-block;
            background-color:{bubble_bg};
            border:1px solid {bubble_border};
            border-radius:16px;
            padding:12px 16px;
            box-shadow:0 2px 4px rgba(0,0,0,0.08);
            max-width:100%;
        ">
            <div style="font-size:15px; line-height:1.4; color:#333; margin-bottom:8px;">
                {text}
            </div>
        </div>
        <div style="margin-top:6px; display:flex; flex-wrap:wrap; gap:6px;">
            <span style="background:#d0e6ff; color:#004a99; padding:4px 8px; border-radius:12px; font-size:12px;">
                Sibling stance: {sibling_stance}
            </span>
            <span style="background:#ebd4ff; color:#5a0099; padding:4px 8px; border-radius:12px; font-size:12px;">
                Wrt sibling: {stance_sibling}
            </span>
            <span style="background:#ffe7ba; color:#a66300; padding:4px 8px; border-radius:12px; font-size:12px;">
                Wrt thesis: {stance_thesis}
            </span>
            <span style="background:#f0f0f0; color:#333; padding:4px 8px; border-radius:12px; font-size:12px;">
                Confidence: {'{:.2%}'.format(confidence)}
            </span>
            <span style="background:#b3eff2; color:#03575b; padding:4px 8px; border-radius:12px; font-size:12px;">
                Is reply: {is_reply}
            </span>
        </div>
    </div>
    """

def display_pro_con_bubbles(results):
    columns = st.columns(len(results))
    for result, column in zip(results, columns):
        with column:
            st.markdown(result['label'])
            df = result['values'].sort_values(by='confidence', ascending=False)
            for _, row in df.iterrows():
                st.markdown(render_argument_bubble(
                                        row['sibling'],
                                        row['sibling_stance'],
                                        row['stance_wrt_sibling'],
                                        row['stance_wrt_thesis'],
                                        row['confidence'],
                                        row['is_reply'],
                                        result['stance_color'],
                                    ), unsafe_allow_html=True)


def display_thesis_visualizations(id, thesis_text, stance_results, stance_filter):
    """
    stance_results = list of dicts with:
      'argument_text', 'sibling_stance', 'stance_wrt_sibling',
      'stance_wrt_thesis', 'confidence'
    """

    # Convert to DataFrame
    df = pd.DataFrame(stance_results)
    if stance_filter != "All":
        df = df[df['stance_wrt_thesis'] == stance_filter.lower()]


    # col_pie, col_gauge = st.columns(2)

    pro_count = (df['stance_wrt_thesis'] == 'pro').sum()
    con_count = (df['stance_wrt_thesis'] == 'con').sum()

    # percentages = {
    #     "Pro": f"{(int(pro_count) * 100 / len(df)):.2f}",
    #     "Con": f"{(int(con_count) * 100 / len(df)):.2f}"
    # }

    bubble_params = [
        {
            "values": df[df['stance_wrt_thesis'] == 'pro'],
            "label": "### 🟢 Pro",
            "stance_color": "pro"
        }, 
        {
            "values": df[df['stance_wrt_thesis'] == 'con'],
            "label": "### 🔴 Con",
            "stance_color": "con"
        }
    ]

    if stance_filter == "Pro":
        bubble_params = [bubble_params[0]]
    elif stance_filter == "Con":
        bubble_params = [bubble_params[1]]

    all_stances = ["pro", "con"]  # pro first
    counts = df["stance_wrt_thesis"].value_counts().reindex(all_stances, fill_value=0).reset_index()
    counts.columns = ["stance", "count"]

    # Define colors
    color_scale = alt.Scale(
        domain=["pro", "con"],
        range=['#2ecc71', '#e74c3c']
    )

    # Create bar chart with custom width
    chart = (
        alt.Chart(counts, width=600)
        .mark_bar(size=100)  # sets custom bar width
        .encode(
            x=alt.X("stance:N", title="Stance", sort=all_stances),  # ensures pro is first
            y=alt.Y("count:Q", title="Count"),
            color=alt.Color("stance:N", scale=color_scale, legend=None)
        )
    )

    col1, col2, col3 = st.columns([1, 2, 1])  # middle column wider
    with col2:
        st.altair_chart(chart, use_container_width=False)
        # st.altair_chart(chart)
    
    display_pro_con_bubbles(bubble_params)

    
# ========================
# 5. Main Logic
# ========================

if "stance_results_cache" not in st.session_state:
    st.session_state.stance_results_cache = {}


if input_mode == "Single Comment":
    # Predefined example comments
    examples = [
        "A fetus or embryo is not a person; therefore, abortion should not be considered murder.",
        "I think taxes on carbon emissions hurt the economy more than they help.",
        "Education reform should focus more on skills than on standardized tests."
    ]

    st.write("##### Examples (click to fill):")
    cols = st.columns(len(examples))
    for i, example in enumerate(examples):
        if cols[i].button(example):
            st.session_state['user_comment'] = example

    # Initialize session state if not exists
    if 'user_comment' not in st.session_state:
        st.session_state['user_comment'] = ""

    user_input = st.text_area("Enter your comment", value=st.session_state['user_comment'], height=150)
    user_input = remove_special_characters(user_input)

    if st.button("Run Analysis") and user_input.strip():
        # --- Task 1: Argumentative classification ---
        arg_class, arg_conf = classify_argumentative(user_input)
        st.session_state.arg_class = arg_class
        st.session_state.arg_conf = arg_conf

        # --- Task 2: Stance classification ---
        if arg_class == "Argumentative":
            # if manual_thesis and manual_thesis_text.strip():
            #     theses = [{"id": "manual", "text": manual_thesis_text.strip()}]
            # else:
            if manual_thesis and manual_thesis_text.strip():
                theses = retrieve_theses(f"{manual_thesis_text.strip()} [SEP] {user_input}", top_k)
                # theses = retrieve_theses(manual_thesis_text.strip(), top_k)
            else:
                theses = retrieve_theses(user_input, top_k)

            st.session_state.theses = theses
            st.session_state.stance_results_cache.clear()

            for id, thesis in enumerate(theses):
                stance_results = classify_stance(user_input, thesis)
                st.session_state.stance_results_cache[id] = stance_results

            mfk = get_overall_topic_embedding(st.session_state.stance_results_cache)
            st.session_state.mfk = mfk
                    
elif input_mode == "Batch Upload":
    uploaded_file = st.file_uploader("Upload CSV or JSON", type=["csv", "json"])
    if uploaded_file:
        if uploaded_file.name.endswith(".csv"):
            df_input = pd.read_csv(uploaded_file)
        else:
            df_input = pd.read_json(uploaded_file)

        st.write("### Uploaded Data Preview")
        st.dataframe(df_input.head())

        if st.button("Run Batch Analysis"):
            st.info("Batch processing not yet implemented in this skeleton.")

if "arg_class" in st.session_state:
    st.subheader("Argumentative Classification result:")
    arg_class = st.session_state.arg_class
    arg_conf = st.session_state.arg_conf
    if arg_class == "Argumentative":
        st.markdown(
            f"<div style='background-color:#d4edda;padding:10px;border-radius:5px;color:#155724;font-weight:bold;'>"
            f"✅ {arg_class} (Confidence: {'{:.2%}'.format(arg_conf)})</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div style='background-color:#f8d7da;padding:10px;border-radius:5px;color:#721c24;font-weight:bold;'>"
            f"❌ {arg_class} (Confidence: {'{:.2%}'.format(arg_conf)})</div>",
            unsafe_allow_html=True
        )

    if arg_class == "Argumentative":
        
        st.header(f"Closest overall topic: {st.session_state.mfk}")
        st.subheader("Stance Classification results:")

        for idx, thesis in enumerate(st.session_state.theses):
            stance_results = st.session_state.stance_results_cache.get(idx, [])

            with st.expander(f"📜 {thesis['thesis']} | {thesis['debate_title']}"):
                st.markdown(
                    f"""
                    <div style="background-color:#f9f9f9; padding:10px; border-radius:8px; border:1px solid #ddd; margin-bottom:16px;">
                        <div style="font-size:1.1em; font-weight:600; color:#333;">{thesis['debate_title']}</div>
                        <div style="font-size:0.9em; color:#666; margin-top:4px;">{thesis['thesis']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                stance_filter = st.radio(
                    "Filter results by stance:",
                    options=["All", "Pro", "Con"],
                    index=0,
                    horizontal=True,
                    key=f"filter_{idx}"
                )

                display_thesis_visualizations(idx, thesis['thesis'], stance_results, stance_filter)
