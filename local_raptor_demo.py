
import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from raptor import (
    RetrievalAugmentation,
    RetrievalAugmentationConfig,
    BaseSummarizationModel,
    BaseQAModel,
)

from raptor.EmbeddingModels import SBertEmbeddingModel


class LocalFLANT5:

    def __init__(self, model_name="google/flan-t5-base"):
        self.device = torch.device("cpu")

        print("Loading shared FLAN-T5 model...")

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


class FLANT5SummarizationModel(BaseSummarizationModel):

    def __init__(self, engine):
        self.engine = engine

    def summarize(self, context, max_tokens=150):

        prompt = (
            "Summarize the following text while preserving "
            "all important information:\n\n"
            + context
        )

        return self.engine.generate(prompt, max_tokens)


class FLANT5QAModel(BaseQAModel):

    def __init__(self, engine):
        self.engine = engine

    def answer_question(self, context, question):

        prompt = (
            "Answer the question using only the given context. "
            "If the answer is unavailable, say you do not know.\n\n"
            f"Context: {context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        return self.engine.generate(prompt, max_tokens=150)

if __name__ == "__main__":

    print("\nInitializing local RAPTOR models...\n")

    embedding_model = SBertEmbeddingModel()
    local_model = LocalFLANT5()
    summarization_model = FLANT5SummarizationModel(local_model)
    qa_model = FLANT5QAModel(local_model)

    config = RetrievalAugmentationConfig(
        embedding_model=embedding_model,
        summarization_model=summarization_model,
        qa_model=qa_model,
        tb_num_layers=3,
        tb_max_tokens=100,
        tb_summarization_length=100,
    )

    print("\nRAPTOR configuration created successfully!")

    with open("demo/sample.txt", "r", encoding="utf-8") as file:
        text = file.read()

    print("\nDocument loaded successfully!")
    print("Document length:", len(text), "characters")

    RA = RetrievalAugmentation(config=config)

    print("\nBuilding RAPTOR tree...")
    RA.add_documents(text)

    print("\nRAPTOR tree constructed successfully!")

    question = "How did Cinderella reach her happy ending?"

    print("\nQuestion:", question)

    answer = RA.answer_question(question=question)

    print("\nRAPTOR Answer:", answer)

    save_path = "demo/cinderella_local"
    RA.save(save_path)

    print("\nRAPTOR tree saved successfully at:", save_path)
