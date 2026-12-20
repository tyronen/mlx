from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from models import reddit_summariser

ADAPTER_DIR = "data/sft-separate"
MERGED_DIR = "data/sft-merged"


def main():
    # Load the base model and tokenizer
    base_model = AutoModelForCausalLM.from_pretrained(reddit_summariser.BASE)
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    tokenizer.pad_token = tokenizer.eos_token

    # Resize embeddings to match your tokenizer (very important!)
    base_model.resize_token_embeddings(len(tokenizer))

    # Load the LoRA adapter (from your SFT directory)
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

    # Merge the adapter weights into the model
    merged_model = model.merge_and_unload()

    # Save the merged model and tokenizer to a new directory
    merged_model.save_pretrained(MERGED_DIR)
    tokenizer.save_pretrained(MERGED_DIR)
    print(f"Merged model and tokenizer saved to {MERGED_DIR}")


if __name__ == "__main__":
    main()
