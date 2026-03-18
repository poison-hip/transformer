import argparse
import torch
import logging
import torch.optim as optim
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from transformer import Transformer
from Dataloder import TranslationDataset, collate_fn

def parse_args():
     args = argparse.ArgumentParser()
     args.add_argument("--data_path", type=str, required=True)
     args.add_argument("--batch_size", type=int, default=16)
     args.add_argument("--epochs", type=int, default=1000)
     args.add_argument("--lr", type=float, default=1e-4)
     args.add_argument("--optim", type=str, choices=["SGD", "Adam"], default="SGD")
     args.add_argument("--src_vocab_size", type=int, required=True)
     args.add_argument("--tgt_vocab_size", type=int, required=True)
     args.add_argument("--save_dir", type=str, default="checkpoint")
     return args.parse_args()

def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    logging.info(f"data path: {args.data_path}")
    logging.info(f"batch_size: {args.batch_size}")
    logging.info(f"epochs: {args.epochs}")
    logging.info(f"lr: {args.lr}")
    logging.info(f"optim: {args.optim}")
    save_dir = Path(args.save_dir)
    if not save_dir.exists():
        save_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"loading dataset from: {args.data_path}")
    dataset = TranslationDataset(args.data_path)
    logging.info(f"dataset size: {len(dataset)}")
    dataloader = DataLoader(dataset=dataset, batch_size=args.batch_size, shuffle=True, 
                            collate_fn=collate_fn)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"device: {device}")

    logging.info("starting build the model")
    model = Transformer(args.src_vocab_size, args.tgt_vocab_size).to(device)
    logging.info("model build succeed")

    if args.optim == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=args.lr)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    cross_loss = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(args.epochs):
        total_loss = 0
        for data in dataloader:
            src = data["src"].to(device)
            tgt_input = data["tgt_input"].to(device)
            tgt_output = data["tgt_output"].to(device)
            src_mask = data["src_mask"].to(device)
            tgt_mask = data["tgt_mask"].to(device)

            logits = model(src, tgt_input, src_mask, tgt_mask)
            loss = cross_loss(logits.reshape(-1, args.tgt_vocab_size),tgt_output.reshape(-1))
            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        if epoch % 10 == 0:
            logging.info(f"epoch={epoch+1}, lr={args.lr}, loss={total_loss / len(dataloader)}") 

    save_path = save_dir / "last.pt"
    torch.save(model.state_dict(), save_path)
    logging.info(f"model saved in {save_path}")

if __name__=="__main__":
    main()