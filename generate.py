#!/usr/bin/env python3
"""Teste le modèle depuis zéro en local CPU : python3 generate.py "Le matin, " """
import sys, torch
from train import GPT, Tokenizer, BLOCK

prompt = sys.argv[1] if len(sys.argv) > 1 else "Le matin, "
ckpt = torch.load("modele.pt", map_location="cpu", weights_only=False)
tok = Tokenizer.load("tokenizer.json")
model = GPT(ckpt["config"]["vocab_size"])
model.load_state_dict(ckpt["state_dict"]); model.eval()
ids = torch.tensor([tok.encode(prompt)])
out = model.generate(ids, 150, temp=0.8, top_k=40)
print(tok.decode(out[0].tolist()))
