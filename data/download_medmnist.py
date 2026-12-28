"""
Script de téléchargement officiel de PneumoniaMNIST (MedMNIST v2 / Zenodo) pour Google Colab / Kaggle.
Ne stocke pas d'archives volumineuses dans Git.
"""
import pathlib
import urllib.request

URL = "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1"

def main():
    dest = pathlib.Path(__file__).resolve().parent / "pneumoniamnist.npz"
    if dest.exists():
        print("Déjà présent :", dest)
        return
    print("Téléchargement de PneumoniaMNIST vers", dest, "...")
    urllib.request.urlretrieve(URL, dest)
    print("Terminé :", dest.stat().st_size, "octets")

if __name__ == "__main__":
    main()
