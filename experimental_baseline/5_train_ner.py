import os
import subprocess

def train_model():
    # 1. Initialize Base Config (Using standard efficiency config)
    # Ensure you have run: python -m spacy init fill-config base_config.cfg config.cfg
    
    print("Starting spaCy training (Weak Supervision Phase)...")
    
    # We assume config.cfg is already generated or we generate it now
    if not os.path.exists("config.cfg"):
        print("Generating config.cfg...")
        base_cmd = "python -m spacy init fill-config base_config.cfg config.cfg"
        subprocess.run(base_cmd, shell=True, check=True)

    # 2. Train
    # Using GPU id 0 if available, else CPU
    cmd = (
        "python -m spacy train config.cfg "
        "--output models/ "
        "--paths.train data/train.spacy "
        "--paths.dev data/dev.spacy "
        "--gpu-id 0" 
    )
    
    try:
        subprocess.run(cmd, shell=True, check=True)
        print("Training Complete. Model saved to models/model-best")
    except subprocess.CalledProcessError:
        print("GPU training failed/unavailable. Retrying on CPU...")
        cmd = cmd.replace("--gpu-id 0", "")
        subprocess.run(cmd, shell=True, check=True)

if __name__ == "__main__":
    train_model()