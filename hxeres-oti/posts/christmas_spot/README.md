# Η πάσα: χριστουγεννιάτικο σποτ του kouponaki.com

Σποτ 30 δευτερολέπτων, κάθετο 9:16, 24 καρέ. Μια μπάλα περνά από τη γειτονιά στο καφενείο, στην κουζίνα της γιαγιάς και στο γιορτινό τραπέζι, και καταλήγει στο γήπεδο, όπου γίνεται η μπάλα του λογότυπου.

- [Βίντεο 1080 × 1920](../../../videos/kouponaki_christmas_spot.mp4) και [για κινητό](../../../videos/kouponaki_christmas_spot_mobile.mp4)
- [Αφήγηση](script.txt), [υπότιτλοι](episode.el.srt), [κείμενο ανάρτησης](post.txt)
- Μοντάζ και χρόνοι: [christmas_spot.json](../../configs/christmas_spot.json)

## Υλικό

- **Πλάνα:** δημιουργήθηκαν με το MiniMax H3 στο Movoa (768p) και είναι στον φάκελο clips. Τα πρόσωπα είναι φανταστικά. Δεν εμφανίζονται παιδιά ούτε σήματα ομάδων.
- **Φωνή:** Alex H, ElevenLabs v4.
- **Μουσική:** «Άγια Νύχτα» του Franz Xaver Gruber (κοινό κτήμα), σε νέα ενορχήστρωση από το spot_music.py με τα δείγματα MuseScore General (άδεια MIT).
- **Γραμματοσειρές:** EB Garamond και Inter, με [SIL Open Font License](../../fonts/EBGaramond-OFL.txt).

## Εξαγωγή

```sh
apt-get install fluidsynth musescore-general-soundfont
pip install numpy scipy pillow opencv-python-headless mido
python3 make_christmas_spot.py --preview
python3 make_christmas_spot.py
```

Η λήψη της φωνής μένει στο .cache, εκτός Git. Σε νέο μηχάνημα η εξαγωγή καλεί ξανά το ElevenLabs (περίπου 240 credits).
