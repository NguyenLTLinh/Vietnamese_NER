# Vietnamese NER - Word2Vec + BiLSTM-CRF

Repository xu ly du lieu tieng Viet va pipeline nhan dang thuc the theo nhan BIO. Lop mo hinh chinh gom pretrained embedding, BiLSTM hai chieu va linear-chain CRF.

## Du lieu

- `data/processed/segmented_documents.csv`: cac cau da tach.
- `data/annotation/ner_annotation_labeled.csv`: annotation token va nhan BIO.
- `data/splits/document_splits.csv`: manifest train/valid/test theo `document_id`.
- `models/vocab.json`, `models/label_mapping.json`, `models/embedding_matrix.npy`: vocabulary, nhan va embedding.

## Chuan bi du lieu NER (buoc 1-5)

```powershell
py -3 src\models\prepare_ner_data.py
```

Script:

1. doc va kiem tra annotation da giam nhan voi `segmented_documents.csv`;
2. ap dung manifest split theo `document_id`;
3. xay dung so ID tu vocabulary va label mapping hien co;
4. chuyen token/nhan thanh mang so, padding ben phai va tao mask/length;
5. kiem tra embedding matrix co cung vocabulary size.

Ket qua mac dinh:

- `data/processed/ner_sequences.npz`;
- `data/processed/ner_sequences.json`.

NPZ gom cac mang `train_input_ids`, `train_label_ids`, `train_mask`, `train_lengths` va tuong ung cho `valid`, `test`. Neu split manifest khong ton tai, dung `--create-splits`. Mac dinh cac sentence key annotation khong co trong segmented chi duoc canh bao; dung `--strict-segmented` de coi day la loi.

Khi dung `.venv`, thay `py -3` bang `.venv\Scripts\python.exe`.

## Vocabulary va embedding

```powershell
py -3 src\models\build_vocab.py
py -3 src\models\build_embedding_matrix.py
```

## Kiem thu

```powershell
py -3 tests\test_prepare_ner_data.py -v
py -3 tests\test_model.py -v
```
