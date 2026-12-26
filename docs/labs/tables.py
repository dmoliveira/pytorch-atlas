"""Read CSV and Parquet

In a telemetry table, an identifier with leading zeros is a string. A missing measurement needs a policy. Declare the schema at ingestion, inspect missing counts and decide which columns belong in the feature matrix.

CSV stores text. Parquet stores typed columns that can be selected independently. This tiny round trip lets you inspect values before and after conversion without downloading a dataset. Converting to float32 matches a default dense PyTorch layer.

Which column contains the missing value? After projecting only rpm, how many rows and columns reach PyTorch?

Only temp is missing a value. Selecting rpm keeps all three records and gives a [3, 1] tensor containing 500, 700 and 600. Reading id as a string preserves the leading zeros.

Select only rows with recorded temperatures and construct a tensor with one feature per row. Keep the IDs for auditing.

Use valid = df.dropna(subset=["temp"]) then valid[["temp"]].to_numpy(dtype="float32"). The double brackets preserve the feature axis.

What is lost if 001 is inferred as an integer?|The leading zeros|The row order|The decimal point of temp

An identifier represents identity. Numeric parsing can erase part of its representation.

pandas · Reading and writing tabular data|https://pandas.pydata.org/docs/user_guide/io.html
"""

from io import BytesIO, StringIO

import pandas as pd
import torch

df = pd.read_csv(
    StringIO("id,temp,rpm\n001,18,500\n002,,700\n003,22,600\n"), dtype={"id": "string"}
)
print(df.isna().sum())
data = BytesIO()
df.to_parquet(data, index=False)
features = pd.read_parquet(data, columns=["rpm"])
x = torch.from_numpy(features.to_numpy(dtype="float32", copy=True))
print(df.id.tolist(), x)
assert df.id.iloc[0] == "001" and x.shape == (3, 1)
