
import streamlit as st

from pdf_processor import process_pdf
from embeddings import build_index
from rag import answer_question


# STEP 1: Configure the application
st.set_page_config(
    page_title="Policy and Contract Q&A",
    page_icon="📄",
    layout="wide"
)


# STEP 2: Display the project title
st.title("📄 Policy and Contract Q&A")

st.write(
    "Upload a policy or contract PDF and ask questions "
    "about its contents. Answers are based on the document."
)

st.divider()


# STEP 3: Initialize session variables
if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# STEP 4: Create the PDF upload section
st.subheader("Upload your PDF document")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)


# STEP 5: Process the uploaded PDF
if uploaded_file is not None:

    st.info(f"Selected document: {uploaded_file.name}")

    if st.button("Process PDF", type="primary"):

        try:
            with st.spinner(
                "Reading PDF and creating embeddings..."
            ):

                pdf_bytes = uploaded_file.getvalue()

                chunks = process_pdf(pdf_bytes)

                if not chunks:
                    st.error(
                        "No readable text found in this PDF."
                    )

                else:
                    index, chunks = build_index(chunks)

                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.document_name = uploaded_file.name

                    st.success(
                        "PDF processed successfully!"
                    )

                    st.write(
                        f"Total chunks created: {len(chunks)}"
                    )

        except Exception as e:
            st.error(f"Error processing PDF: {e}")


st.divider()


# STEP 6: Display document information
if st.session_state.index is not None:

    st.subheader("Document Information")

    st.write(
        f"Uploaded document: "
        f"**{st.session_state.document_name}**"
    )

    st.write(
        f"Total text chunks: "
        f"**{len(st.session_state.chunks)}**"
    )

    st.divider()


    # STEP 7: Create the question section
    st.subheader("Ask a question")

    with st.form("question_form"):

        question = st.text_input(
            "Enter your question about the document:"
        )

        ask_button = st.form_submit_button("Ask")


    # STEP 8: Generate the answer
    if ask_button:

        if question.strip():

            try:
                with st.spinner(
                    "Searching the document and generating an answer..."
                ):

                    result = answer_question(
                        question,
                        st.session_state.index,
                        st.session_state.chunks
                    )

                st.subheader("Answer")

                st.write(result["answer"])


                # STEP 9: Display source passages
                if result["sources"]:

                    st.subheader("Sources")

                    for i, source in enumerate(
                        result["sources"], start=1
                    ):

                        with st.expander(
                            f"Source {i} - Page {source['page']}"
                        ):

                            st.write(
                                f"**Page number:** {source['page']}"
                            )

                            st.write(
                                "**Original source passage:**"
                            )

                            st.write(source["text"])

                            st.caption(
                                f"Similarity score: "
                                f"{source['score']:.3f}"
                            )

                else:
                    st.warning(
                        "No relevant source passage was found."
                    )

            except Exception as e:
                st.error(f"Error generating answer: {e}")

        else:
            st.warning("Please enter a question.")


else:

    st.info(
        "Please upload a PDF and click Process PDF "
        "before asking questions."
    )


# STEP 10: Display footer
st.divider()

st.caption(
    "Policy and Contract Q&A | "
    "AI-powered document question answering using RAG"
)
