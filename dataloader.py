from torch.utils.data import Dataset, DataLoader


train_dataset = custom_dataset(anotations_file='train_annotations.json', img_dir='train_images/')

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)