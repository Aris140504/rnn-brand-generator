"""
api.py — Flask Backend untuk RNN Brand Name Generator (Vercel Ready)
===================================================================
Menghubungkan model PyTorch (ConditionedBrandRNN) dengan website.
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import json
import torch
import torch.nn as nn
import os

# ─────────────────────────────────────────
# 1. INISIALISASI FLASK & JALUR DIREKTORI
# ─────────────────────────────────────────
app = Flask(__name__, static_folder="static")
CORS(app)  # Izinkan request dari browser (cross-origin)

# Pastikan arah load file menggunakan os.path yang dinamis untuk serverless hosting
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_brand_rnn_model.pth")
JSON_PATH = os.path.join(BASE_DIR, "char2idx.json")

# Kumpulan peta nama industri (Global agar bisa diakses oleh semua endpoint)
INDUSTRY_MAP = {
    0:"Aerospace & Defense", 1:"Air Freight & Logistics", 2:"Airlines",
    3:"Auto Components", 4:"Automobiles", 5:"Banks", 6:"Beverages",
    7:"Biotechnology", 8:"Building Products", 9:"Capital Markets",
    10:"Chemicals", 11:"Commercial Services & Supplies",
    12:"Communications Equipment", 13:"Construction & Engineering",
    14:"Construction Materials", 15:"Consumer Finance",
    16:"Containers & Packaging", 17:"Distributors",
    18:"Diversified Consumer Services", 19:"Diversified Financial Services",
    20:"Diversified Telecommunication Services", 21:"Electric Utilities",
    22:"Electrical Equipment",
    23:"Electronic Equipment, Instruments & Components",
    24:"Energy Equipment & Services", 25:"Entertainment",
    26:"Equity REITs", 27:"Food & Staples Retailing", 28:"Food Products",
    29:"Gas Utilities", 30:"Health Care Equipment & Supplies",
    31:"Health Care Providers & Services", 32:"Health Care Technology",
    33:"Hotels, Restaurants & Leisure", 34:"Household Durables",
    35:"Household Products", 36:"IT Services",
    37:"Independent Power and Renewable Energy",
    38:"Industrial Conglomerates", 39:"Insurance",
    40:"Interactive Media & Services",
    41:"Internet & Direct Marketing Retail", 42:"Leisure Products",
    43:"Life Sciences Tools & Services", 44:"Machinery", 45:"Marine",
    46:"Media", 47:"Metals & Mining", 48:"Mortgage REITs",
    49:"Multi-Utilities", 50:"Multiline Retail",
    51:"Oil, Gas & Consumable Fuels", 52:"Paper & Forest Products",
    53:"Personal Products", 54:"Pharmaceuticals",
    55:"Professional Services",
    56:"Real Estate Management & Development", 57:"Road & Rail",
    58:"Semiconductors & Semiconductor Equipment", 59:"Software",
    60:"Specialty Retail",
    61:"Technology Hardware, Storage & Peripherals",
    62:"Textiles, Apparel & Luxury Goods",
    63:"Thrifts & Mortgage Finance", 64:"Tobacco",
    65:"Trading Companies & Distributors", 66:"Water Utilities",
    67:"Wireless Telecommunication Services"
}

# ─────────────────────────────────────────
# 2. KONSTANTA & TOKEN KHUSUS
# ─────────────────────────────────────────
SOS_TOKEN = '<'
EOS_TOKEN = '>'
PAD_TOKEN = ' '

# ─────────────────────────────────────────
# 3. ARSITEKTUR MODEL RNN
# ─────────────────────────────────────────
class ConditionedBrandRNN(nn.Module):
    def __init__(self, vocab_size, num_industries,
                 char_embed_dim=64, ind_embed_dim=32,
                 hidden_dim=256, num_layers=2):
        super(ConditionedBrandRNN, self).__init__()

        # Layer 1: Embedding karakter
        self.char_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=char_embed_dim
        )

        # Layer 2: Embedding industri (conditioning mechanism)
        self.industry_embedding = nn.Embedding(
            num_embeddings=num_industries,
            embedding_dim=ind_embed_dim
        )

        # Layer 3: RNN inti
        rnn_input_dim = char_embed_dim + ind_embed_dim
        self.rnn = nn.RNN(
            input_size=rnn_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )

        # Layer 4: Linear output
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, char_inputs, industry_inputs):
        char_embeds = self.char_embedding(char_inputs)
        ind_embeds  = self.industry_embedding(industry_inputs)

        seq_len    = char_inputs.size(1)
        ind_embeds = ind_embeds.unsqueeze(1).repeat(1, seq_len, 1)

        combined   = torch.cat((char_embeds, ind_embeds), dim=2)
        rnn_out, _ = self.rnn(combined)
        output     = self.fc(rnn_out)
        return output

# ─────────────────────────────────────────
# 4. LOAD MODEL & KAMUS KARAKTER
# ─────────────────────────────────────────
# Vercel menggunakan infrastruktur Serverless CPU, pastikan fallback berjalan baik
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Muat kamus karakter dari JSON_PATH yang sudah didefinisikan secara aman
with open(JSON_PATH, "r") as f:
    char2idx = json.load(f)

idx2char   = {v: k for k, v in char2idx.items()}
vocab_size = len(char2idx)

# Bangun dan muat bobot model
model = ConditionedBrandRNN(
    vocab_size=30,
    num_industries=68,
    char_embed_dim=64,
    ind_embed_dim=32,
    hidden_dim=256,
    num_layers=2
).to(device)

# Memuat model dari MODEL_PATH dengan map_location device agar aman di serverless CPU
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)
model.eval()  # Matikan dropout saat inferensi
print(f"✅ Model dimuat pada device: {device}")

# ─────────────────────────────────────────
# 5. FUNGSI GENERASI NAMA (AUTOREGRESIF)
# ─────────────────────────────────────────
def generate_brand_name(industry_idx: int, temperature: float = 0.7, max_len: int = 25) -> str:
    with torch.no_grad():
        generated_name = ""

        # Seed: token SOS
        char_input     = torch.tensor([[char2idx[SOS_TOKEN]]], dtype=torch.long).to(device)
        industry_input = torch.tensor([industry_idx], dtype=torch.long).to(device)

        for _ in range(max_len):
            outputs = model(char_input, industry_input)
            logits = outputs[0, -1, :] / temperature

            probs         = torch.softmax(logits, dim=-1)
            predicted_idx = torch.multinomial(probs, num_samples=1).item()
            predicted_char = idx2char[predicted_idx]

            if predicted_char == EOS_TOKEN:
                break

            if predicted_char != PAD_TOKEN:
                generated_name += predicted_char

            new_char   = torch.tensor([[predicted_idx]], dtype=torch.long).to(device)
            char_input = torch.cat((char_input, new_char), dim=1)

    return generated_name.capitalize()

# ─────────────────────────────────────────
# 6. API ENDPOINT
# ─────────────────────────────────────────
@app.route("/")
def index():
    """Sajikan halaman utama website."""
    return send_from_directory("static", "index.html")

@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json() or {}

    # Validasi input
    industry_idx = data.get("industry_idx")
    count        = int(data.get("count", 5))
    temperature  = float(data.get("temperature", 0.7))

    if industry_idx is None:
        return jsonify({"error": "industry_idx wajib diisi"}), 400
    if not (0 <= int(industry_idx) <= 67):
        return jsonify({"error": "industry_idx harus antara 0–67"}), 400

    industry_idx = int(industry_idx)
    count        = max(1, min(count, 20))         # Batas 1–20 nama
    temperature  = max(0.1, min(temperature, 2.0)) # Batas suhu

    # Generate nama-nama brand
    names = [
        generate_brand_name(industry_idx, temperature)
        for _ in range(count)
    ]

    return jsonify({
        "industry_idx": industry_idx,
        "industry":     INDUSTRY_MAP.get(industry_idx, "Unknown"),
        "count":        len(names),
        "temperature":  temperature,
        "names":        names
    })

@app.route("/industries", methods=["GET"])
def get_industries():
    """GET /industries → mengambil data lengkap industri dari INDUSTRY_MAP otomatis."""
    industries = [
        {"idx": k, "name": v}
        for k, v in sorted(INDUSTRY_MAP.items())
    ]
    return jsonify(industries)

# ─────────────────────────────────────────
# 7. ENTRY POINT
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 Server berjalan di: http://localhost:5000")
    print("📡 Endpoint: POST /generate")
    app.run(debug=True, host="0.0.0.0", port=5000)