import pandas as pd

def temporal_split(df, train_end=34, val_start=None) -> dict[str, pd.DataFrame]:
    
    labeled = df[df['y'].notna()]
    ts = labeled["time_step"]
    if val_start is not None and  not (1 < val_start <= train_end):
        raise ValueError(f"val_start doit être dans ]1, {train_end}], reçu {val_start}")
    
    
    split = {"test": labeled[ts > train_end]}
    if val_start is None:
        split["train"] = labeled[ts <= train_end]
    else:
        split["train"] = labeled[ts < val_start]
        split["val"] = labeled[ts.between(val_start,train_end)]
                
    return split
    
    # retire les unknown, renvoie {"train", "val", "test"}