"""
Run this snippet at the end of Phase-1/thesis.ipynb on Kaggle to export your trained weights
for VoiceGuard AI's backend/models/ folder.
"""

EXPORT_KAGGLE_SNIPPET = """
# Paste and run at the end of Phase-1/thesis.ipynb on Kaggle:
hybrid_model_big.save('/kaggle/working/hybrid_cnn_lstm.keras')
cnn_model.save('/kaggle/working/baseline_cnn.keras')
print("Saved hybrid_cnn_lstm.keras and baseline_cnn.keras! Download them into voiceguard-app/backend/models/.")
"""

if __name__ == "__main__":
    print(EXPORT_KAGGLE_SNIPPET.strip())
