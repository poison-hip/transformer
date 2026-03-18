import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from utils import check_json_path, load_json_data


class TranslationDataset(Dataset):
    def __init__(self, data_path):
        super().__init__()
        self.data_path = check_json_path(data_path)
        self.data = load_json_data(self.data_path)  # -> list[dict]

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        sample = self.data[index]
        src = torch.tensor(sample["src"], dtype=torch.long)
        tgt = torch.tensor(sample["tgt"], dtype=torch.long)
        return {"src": src, "tgt": tgt}

def collate_fn(batch_data):
    if batch_data is None or len(batch_data) == 0:
        raise ValueError("The batch_data is empty")
    if not isinstance(batch_data, list):
        raise TypeError(f"The batch_data is not list: {type(batch_data).__name__}")

    pad_id = 0
    src_data = [data["src"] for data in batch_data]
    tgt_data = [data["tgt"] for data in batch_data]

    src = pad_sequence(src_data, batch_first=True, padding_value=pad_id)
    tgt = pad_sequence(tgt_data, batch_first=True, padding_value=pad_id)

    tgt_input = tgt[:, :-1]
    tgt_output = tgt[:, 1:]

    src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)

    tgt_pad_mask = (tgt_input != pad_id).unsqueeze(1).unsqueeze(2)
    tgt_len = tgt_input.size(1)
    causal_mask = torch.tril(
        torch.ones(tgt_len, tgt_len, dtype=torch.bool, device=tgt_input.device)
    ).unsqueeze(0).unsqueeze(1)
    tgt_mask = tgt_pad_mask & causal_mask

    return {
        "src": src,
        "tgt_input": tgt_input,
        "tgt_output": tgt_output,
        "src_mask": src_mask,
        "tgt_mask": tgt_mask,
    }
