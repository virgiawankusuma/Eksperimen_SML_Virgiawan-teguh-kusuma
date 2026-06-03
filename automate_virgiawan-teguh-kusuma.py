import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def run_preprocessing(input_path, output_path):
    print(f"Mulai baca data dari {input_path}...")
    df = pd.read_csv(input_path)

    # Handle missing values
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Hapus duplikat
    df.drop_duplicates(inplace=True)

    # Encode data kategorikal
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    # Scaling fitur
    target_col = 'loan_status'
    if target_col in df.columns:
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        
        # Gabungin lagi dan save
        df_clean = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)
        df_clean.to_csv(output_path, index=False)
        print(f"Beres! Data bersih udah disave ke {output_path}")
        return df_clean
    else:
        print(f"Error: Kolom target {target_col} gak ketemu.")
        return None

# Blok ini buat ngetes jalanin scriptnya langsung
if __name__ == "__main__":
    RAW_DATA = "loan_data.csv"
    CLEAN_DATA = "loan_data_clean.csv"
    run_preprocessing(RAW_DATA, CLEAN_DATA)