
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from raptor import (
    RetrievalAugmentation,
    RetrievalAugmentationConfig,
    BaseQAModel,
)

from raptor.EmbeddingModels import SBertEmbeddingModel
from raptor.utils import (
    distances_from_embeddings,
    indices_of_nearest_neighbors_from_distances,
    get_text,
)


class LocalFLANT5:

    def __init__(self, model_name="google/flan-t5-base"):
        self.device = torch.device("cpu")

        print("Loading FLAN-T5 model...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name
        ).to(self.device)

        self.model.eval()

        print("FLAN-T5 loaded successfully!")

    def generate(self, prompt, max_tokens=150):
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                num_beams=2
            )

        return self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )


class FLANT5QAModel(BaseQAModel):

    def __init__(self, engine):
        self.engine = engine

    def answer_question(self, context, question):

        prompt = (
            "You are a question-answering system. "
            "Read the context carefully and answer the question "
            "using facts explicitly stated in the context. "
            "Do not copy unrelated sentences. "
            "Give a short, direct answer in one or two sentences.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Direct answer:"
        )

        return self.engine.generate(prompt, max_tokens=100)


if __name__ == "__main__":

    print("\nInitializing models...\n")

    embedding_model = SBertEmbeddingModel()
    local_model = LocalFLANT5()
    qa_model = FLANT5QAModel(local_model)

    config = RetrievalAugmentationConfig(
        embedding_model=embedding_model,
        qa_model=qa_model,
    )

    print("\nLoading previously saved RAPTOR tree...")

    RA = RetrievalAugmentation(
        config=config,
        tree="demo/cinderella_local"
    )

    print("\nSaved RAPTOR tree loaded successfully!")

    print("\nTree statistics:")
    print("Total nodes:", len(RA.tree.all_nodes))
    print("Leaf nodes:", len(RA.tree.leaf_nodes))
    print("Root nodes:", len(RA.tree.root_nodes))
    print("Tree layers:", RA.tree.num_layers)

    questions = [
        "How did Cinderella reach her happy ending?",
        "Who helped Cinderella attend the royal ball?",
        "What happened to Cinderella's glass slipper?"
    ]

    # Use only original document passages (leaf nodes).
    leaf_nodes = list(RA.tree.leaf_nodes.values())

    embeddings = [
        node.embeddings["EMB"] for node in leaf_nodes
    ]

    for question in questions:

        print("\n" + "=" * 70)
        print("Question:", question)

        query_embedding = RA.retriever.create_embedding(question)

        distances = distances_from_embeddings(
            query_embedding,
            embeddings
        )

        indices = indices_of_nearest_neighbors_from_distances(
            distances
        )

        selected_nodes = [
            leaf_nodes[idx] for idx in indices[:3]
        ]

        context = get_text(selected_nodes)

        print("\nRetrieved Context:")
        print(context)

        answer = RA.qa_model.answer_question(context, question)

        print("\nAnswer:", answer)
