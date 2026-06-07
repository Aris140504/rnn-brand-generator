import json
import torch
import torch.nn as nn


#Dafatar Industir beserta Indeksnya
raw_industries = [
    {'Industry': 'Chemicals', 'Industry_Idx': 10}, {'Industry': 'Food Products', 'Industry_Idx': 28}, 
    {'Industry': 'Real Estate Management & Development', 'Industry_Idx': 56}, {'Industry': 'Commercial Services & Supplies', 'Industry_Idx': 11}, 
    {'Industry': 'Metals & Mining', 'Industry_Idx': 47}, {'Industry': 'Oil, Gas & Consumable Fuels', 'Industry_Idx': 51}, 
    {'Industry': 'Energy Equipment & Services', 'Industry_Idx': 24}, {'Industry': 'Construction Materials', 'Industry_Idx': 14}, 
    {'Industry': 'Diversified Consumer Services', 'Industry_Idx': 18}, {'Industry': 'Household Durables', 'Industry_Idx': 34}, 
    {'Industry': 'Construction & Engineering', 'Industry_Idx': 13}, {'Industry': 'IT Services', 'Industry_Idx': 36}, 
    {'Industry': 'Personal Products', 'Industry_Idx': 53}, {'Industry': 'Hotels, Restaurants & Leisure', 'Industry_Idx': 33}, 
    {'Industry': 'Internet & Direct Marketing Retail', 'Industry_Idx': 41}, {'Industry': 'Beverages', 'Industry_Idx': 6}, 
    {'Industry': 'Tobacco', 'Industry_Idx': 64}, {'Industry': 'Textiles, Apparel & Luxury Goods', 'Industry_Idx': 62}, 
    {'Industry': 'Machinery', 'Industry_Idx': 44}, {'Industry': 'Specialty Retail', 'Industry_Idx': 60}, 
    {'Industry': 'Paper & Forest Products', 'Industry_Idx': 52}, {'Industry': 'Building Products', 'Industry_Idx': 8}, 
    {'Industry': 'Equity Real Estate \nInvestment Trusts \n(REITs)', 'Industry_Idx': 26}, {'Industry': 'Auto Components', 'Industry_Idx': 3}, 
    {'Industry': 'Household Products', 'Industry_Idx': 35}, {'Industry': 'Containers & Packaging', 'Industry_Idx': 16}, 
    {'Industry': 'Industrial Conglomerates', 'Industry_Idx': 38}, {'Industry': 'Media', 'Industry_Idx': 46}, 
    {'Industry': 'Capital Markets', 'Industry_Idx': 9}, {'Industry': 'Aerospace & Defense', 'Industry_Idx': 0}, 
    {'Industry': 'Pharmaceuticals', 'Industry_Idx': 54}, {'Industry': 'Life Sciences Tools & Services', 'Industry_Idx': 43}, 
    {'Industry': 'Health Care Equipment & Supplies', 'Industry_Idx': 30}, {'Industry': 'Health Care Providers & Services', 'Industry_Idx': 31}, 
    {'Industry': 'Biotechnology', 'Industry_Idx': 7}, {'Industry': 'Health Care Technology', 'Industry_Idx': 32}, 
    {'Industry': 'Professional Services', 'Industry_Idx': 55}, {'Industry': 'Electronic Equipment, Instruments & Components', 'Industry_Idx': 23}, 
    {'Industry': 'Electrical Equipment', 'Industry_Idx': 22}, {'Industry': 'Communications Equipment', 'Industry_Idx': 12}, 
    {'Industry': 'Leisure Products', 'Industry_Idx': 42}, {'Industry': 'Food & Staples Retailing', 'Industry_Idx': 27}, 
    {'Industry': 'Trading Companies & Distributors', 'Industry_Idx': 65}, {'Industry': 'Technology Hardware, Storage & Peripherals', 'Industry_Idx': 61}, 
    {'Industry': 'Semiconductors & Semiconductor Equipment', 'Industry_Idx': 58}, {'Industry': 'Software', 'Industry_Idx': 59}, 
    {'Industry': 'Diversified Financial Services', 'Industry_Idx': 19}, {'Industry': 'Entertainment', 'Industry_Idx': 25}, 
    {'Industry': 'Automobiles', 'Industry_Idx': 4}, {'Industry': 'Distributors', 'Industry_Idx': 17}, 
    {'Industry': 'Road & Rail', 'Industry_Idx': 57}, {'Industry': 'Air Freight & Logistics', 'Industry_Idx': 1}, 
    {'Industry': 'Marine', 'Industry_Idx': 45}, {'Industry': 'Airlines', 'Industry_Idx': 2}, 
    {'Industry': 'Diversified Telecommunication Services', 'Industry_Idx': 20}, {'Industry': 'Wireless Telecommunication Services', 'Industry_Idx': 67}, 
    {'Industry': 'Electric Utilities', 'Industry_Idx': 21}, {'Industry': 'Multi-Utilities', 'Industry_Idx': 49}, 
    {'Industry': 'Independent Power and Renewable Electricity Producers', 'Industry_Idx': 37}, {'Industry': 'Gas Utilities', 'Industry_Idx': 29}, 
    {'Industry': 'Water Utilities', 'Industry_Idx': 66}, {'Industry': 'Multiline Retail', 'Industry_Idx': 50}, 
    {'Industry': 'Consumer Finance', 'Industry_Idx': 15}, {'Industry': 'Banks', 'Industry_Idx': 5}, 
    {'Industry': 'Thrifts & Mortgage Finance', 'Industry_Idx': 63}, {'Industry': 'Mortgage Real Estate Investment \nTrusts (REITs)', 'Industry_Idx': 48}, 
    {'Industry': 'Insurance', 'Industry_Idx': 39}, {'Industry': 'Interactive Media & Services', 'Industry_Idx': 40}
]
# Baca kamus index karakter (huruf : angka)
with open('char2idx.json', 'r') as f:
    char2idx = json.load(f)

# Buat kebalikannya untuk translasi angka ke huruf saat cetak hasil (angka : huruf)
idx2char = {v: k for k, v in char2idx.items()}
vocab_size = len(char2idx)
max_len = 25



SOS_TOKEN = '<'
EOS_TOKEN = '>'
PAD_TOKEN = ' '

# Arsitketur Model
class ConditionedBrandRNN(nn.Module):
    def __init__(self, vocab_size, num_industries, char_embed_dim=64, ind_embed_dim=32, hidden_dim=256, num_layers=2):
        super(ConditionedBrandRNN, self).__init__()

        # 1. Embedding Layer untuk Karakter
        self.char_embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=char_embed_dim)

        # 2. Embedding Layer untuk Kategori Industri (Conditioning Mechanism)
        self.industry_embedding = nn.Embedding(num_embeddings=num_industries, embedding_dim=ind_embed_dim)

        # 3. Lapisan rnn (Menerima gabungan Vektor Karakter + Vektor Industri)
        # Total dimensi input rnn = dimensi embedding karakter + dimensi embedding industri
        rnn_input_dim = char_embed_dim + ind_embed_dim
        self.rnn = nn.RNN(
            input_size=rnn_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )

        # 4. Lapisan Output (Linear Layer untuk memprediksi karakter berikutnya dari vocab)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, char_inputs, industry_inputs):
        # char_inputs shape: (Batch Size, Seq Len)
        # industry_inputs shape: (Batch Size)

        # Get embeddings
        char_embeds = self.char_embedding(char_inputs) # Shape: (Batch Size, Seq Len, char_embed_dim)
        ind_embeds = self.industry_embedding(industry_inputs) # Shape: (Batch Size, ind_embed_dim)

        # Squeeze & Repeat embedding industri agar dimensi panjangnya (Seq Len) cocok dengan sekuens karakter
        # Ubah dari (Batch Size, ind_embed_dim) menjadi (Batch Size, Seq Len, ind_embed_dim)
        seq_len = char_inputs.size(1)
        ind_embeds = ind_embeds.unsqueeze(1).repeat(1, seq_len, 1)

        # CONCATENATION: Gabungkan informasi karakter dan informasi industri
        # Shape akhir: (Batch Size, Seq Len, char_embed_dim + ind_embed_dim)
        combined_inputs = torch.cat((char_embeds, ind_embeds), dim=2)

        # Alirkan ke rnn
        rnn_out, _ = self.rnn(combined_inputs) # Shape: (Batch Size, Seq Len, hidden_dim)

        # Proyeksikan output rnn ke ruang vocab size
        output = self.fc(rnn_out) # Shape: (Batch Size, Seq Len, vocab_size)

        return output
    
# Muat model yang telah dilatih
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ConditionedBrandRNN(
    vocab_size=30,
    num_industries=68,
    char_embed_dim=64,
    ind_embed_dim=32,
    hidden_dim=256,
    num_layers=2
).to(device)

model.load_state_dict(torch.load('best_brand_rnn_model.pth', map_location=device))
model.to(device)
model.eval()

# Fungsi membangun nama
def generate_brand_name(model, industry_idx, char2idx, idx2char, max_len=25, temperature=0.7):
    """
    Fungsi untuk menghasilkan nama brand baru secara kreatif berdasarkan kategori industri.
    """
    model.eval()  # Langkah 1: Matikan mode training (nonaktifkan dropout)

    with torch.no_grad():  # Langkah 2: Matikan pencatatan gradien demi hemat memori
        # Mulai sekuens dengan token SOS (<)
        generated_name = ""

        # Siapkan Tensor Input Awal
        # char_input shape: (Batch Size=1, Seq Len=1) -> [[ index_SOS ]]
        char_input = torch.tensor([[char2idx[SOS_TOKEN]]], dtype=torch.long).to(device)
        industry_input = torch.tensor([industry_idx], dtype=torch.long).to(device)

        # Loop Autoregresif: Minta model menebak huruf berikutnya satu per satu
        for _ in range(max_len):
            # Forward pass: Masukkan huruf yang sudah terbentuk sejauh ini + kode industri
            outputs = model(char_input, industry_input)  # Shape: (1, Seq Len, Vocab Size)

            # Ambil nilai logits (skor huruf) pada posisi karakter PALING TERAKHIR
            next_char_logits = outputs[0, -1, :]  # Shape: (Vocab Size)

            # Terapkan Kontrol Kreativitas (Temperature Scaling)
            next_char_logits = next_char_logits / temperature

            # Ubah skor mentah menjadi distribusi probabilitas (0 sampai 1)
            probabilities = torch.softmax(next_char_logits, dim=-1)

            # Lakukan Sampling Kategori (Multinomial) agar hasilnya bervariasi dan kreatif
            # (Bukan sekadar mengambil yang paling tinggi/argmax terus-menerus)
            predicted_idx = torch.multinomial(probabilities, num_samples=1).item()

            # Terjemahkan angka indeks kembali menjadi karakter asli
            predicted_char = idx2char[predicted_idx]

            # JIKA model mengeluarkan token EOS (>), artinya nama sudah selesai dibuat!
            if predicted_char == EOS_TOKEN:
                break

            # Jika bukan EOS dan bukan PAD, gabungkan huruf ke string nama brand
            if predicted_char != PAD_TOKEN:
                generated_name += predicted_char

            # UPDATE INPUT: Masukkan huruf baru yang baru saja ditebak ke dalam sekuens input
            # Untuk digunakan sebagai modal tebakan di iterasi berikutnya
            new_char_tensor = torch.tensor([[predicted_idx]], dtype=torch.long).to(device)
            char_input = torch.cat((char_input, new_char_tensor), dim=1)  # Urutan input memanjang

        return generated_name


# Cara Pakai
def main():
    print("\nGENERATOR NAMA BRAND")
    print("-" * 40)
    
    
    while True:
        
            
        try:
            # Menggunakan teks petunjuk agar pengguna tahu cara keluar selain ESC
            teks_input = input("\nMasukkan Index Industri: ")
            
            # Opsi keluar tambahan jika tombol ESC terlewat saat input aktif
            # if teks_input.strip() == '0':
            #     print("Menghentikan program...")
            #     break
                
            input_industri = int(teks_input)
            banyakNama = int(input("Jumlah nama yang ingin dibangun: "))
            
            # Cari industri yang sesuai
            industri_ditemukan = False
            for item in raw_industries:
                if item['Industry_Idx'] == input_industri:
                    print(f"\nMembangkitkan {banyakNama} Alternatif Nama Brand Baru untuk kategori {item['Industry']}:")
                    print("\n")
                    industri_ditemukan = True
                    break
            
            if not industri_ditemukan:
                print("Index Industri tidak ditemukan di dalam data.")
                continue

            # Jalankan generator nama
            for i in range(banyakNama):
                nama_baru = generate_brand_name(model, industry_idx=input_industri, char2idx=char2idx, idx2char=idx2char, temperature=0.7)
                print(f"   {i+1}. {nama_baru.capitalize()}")
                
        except ValueError:
            # Menangkap kesalahan jika pengguna memasukkan huruf, bukan angka
            print("Masukkan input angka yang valid!")
            
        except KeyboardInterrupt:
            # MENANGKAP TOMBOL CTRL + C
            print("\nMenghentikan program secara aman...")
            break  # Keluar dari while loop dan menghentikan program
            
        except Exception as e:
            # Menangkap kesalahan tidak terduga lainnya
            print(f"Terjadi kesalahan: {e}")

# Struktur __main__ yang benar ditempatkan di paling bawah luar kode
if __name__ == "__main__":
    main()

    


