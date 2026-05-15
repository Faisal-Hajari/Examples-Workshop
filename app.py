import os
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import tempfile

import streamlit as st
from PIL import Image

from backend import EmbeddingBackend, ImageSearch

CACHE_PATH = "embeddings_cache_cropped.pkl"
TOP_K = 3
GRID_COLUMNS = 3

device = "cuda" if __import__("torch").cuda.is_available() else "cpu"


@st.cache_resource
def load_search():
    backend = EmbeddingBackend(device=device)
    return ImageSearch(backend, cache_path=CACHE_PATH)


def show_results(results: list[tuple[str, float]]):
    if not results:
        st.warning("No results found.")
        return

    cols = st.columns(GRID_COLUMNS)
    for i, (path, score) in enumerate(results):
        with cols[i % GRID_COLUMNS]:
            st.image(path, use_container_width=True)
            st.caption(f"{os.path.basename(path)}\nscore: {score:.3f}")


st.set_page_config(page_title="Image Search", layout="wide")
st.title("CLIP Image Search")

search = load_search()

if not search.cache:
    st.info(
        f"No indexed images yet. Build the cache at `{CACHE_PATH}` "
        "with `ImageSearch.index_image()` before searching."
    )
    st.stop()

st.caption(f"Indexed images: {len(search.cache)} · cache: `{CACHE_PATH}` · device: `{device}`")

tab_text, tab_image = st.tabs(["Search by text", "Search by image"])

with tab_text:
    query = st.text_input("Describe what you're looking for", placeholder="cool cat with sunglasses")
    if st.button("Search", key="text_search") and query.strip():
        with st.spinner("Searching..."):
            results = search.search_text(query.strip(), k=TOP_K)
        st.subheader(f"Top {TOP_K} matches")
        show_results(results)

with tab_image:
    uploaded = st.file_uploader("Upload a query image", type=["png", "jpg", "jpeg", "webp"])
    if uploaded and st.button("Search", key="image_search"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1]) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name
        try:
            st.image(Image.open(uploaded), caption="Query image", width=300)
            with st.spinner("Searching..."):
                results = search.search_image(tmp_path, k=TOP_K)
            st.subheader(f"Top {TOP_K} matches")
            show_results(results)
        finally:
            os.unlink(tmp_path)
