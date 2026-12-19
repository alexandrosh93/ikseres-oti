# Παπά, ντύθου. Πάμε γήπεδο.

Χριστουγεννιάτικη ιστορία μυθοπλασίας του Kouponaki. Μέσα σε είκοσι χρόνια αλλάζουν τα πρόσωπα που δίνουν και παίρνουν τον κόκκινο φάκελο. Τα εισιτήρια και οι θέσεις 07 και 08 σχεδιάστηκαν για την ιστορία. Οι πραγματικές φωτογραφίες των γηπέδων παραπέμπουν στις Κυριακές των Κυπρίων φιλάθλων.

Η δεύτερη εκδοχή ξεκινά με την ατάκα «Παπά… Ντύθου. Πάμε γήπεδο.» από την ίδια ηχογράφηση. Η φράση επιστρέφει όταν ο γιος δίνει τον φάκελο στον πατέρα. Τα πρώτα 2,6 δευτερόλεπτα ακούγεται μόνο η φωνή. Το βίντεο διαρκεί 57,3 δευτερόλεπτα. Στο αρχείο ρυθμίσεων οι χρόνοι της κύριας ιστορίας μετρούν από το τέλος της εισαγωγής. Οι εξωτερικοί υπότιτλοι μετρούν από την αρχή του βίντεο.

## Βίντεο και κείμενα

- [Βίντεο 1080 × 1920](../../../videos/hxeres_oti_christmas.mp4) και [βίντεο 720 × 1280](../../../videos/hxeres_oti_christmas_mobile.mp4)
- [Αφήγηση](script.txt), [υπότιτλοι](episode.el.srt) και [κείμενο ανάρτησης](post.txt)

## Εικόνες και άδειες

Οι δώδεκα πρωτότυπες εικονογραφήσεις στα αρχεία childhood.png, reunion.png και sundays.png δημιουργήθηκαν με το εργαλείο εικόνας του ChatGPT. Οι χαρακτήρες είναι φανταστικοί. Στο άλμπουμ εμφανίζονται τέσσερις φωτογραφίες από το Wikimedia Commons, σε μικρότερη κλίμακα και με προοπτική μέσα σε χάρτινα πλαίσια. Οι ίδιες άδειες ισχύουν για τις αντίστοιχες διαμορφωμένες φωτογραφίες.

| Γήπεδο | Πρωτότυπο και δημιουργός | Άδεια |
|---|---|---|
| Μακάρειο | [NeaSalaminaFans16.jpg](https://commons.wikimedia.org/wiki/File:NeaSalaminaFans16.jpg) · www.neasalamis.com.cy | Αναφορά δικαιούχου |
| Τσίρειο | [Tsirion Stadium 07](https://commons.wikimedia.org/wiki/File:Tsirion_Stadium_07.JPG) · Xaris333 | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| ΓΣΠ | [APOEL - Real Madrid](https://commons.wikimedia.org/wiki/File:APOEL_-_real_madrid_%287025923247%29.jpg) · George M. Groutas | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| Αντώνης Παπαδόπουλος | [Anorthosis stadium, Larnaca](https://commons.wikimedia.org/wiki/File:A%40a_Anorthosis_stadium_%22Antonis_Papadopoulos%22_Larnaca_Cyprus_-_panoramio_%281%29.jpg) · An. Antoniou | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |

## Ήχος

Η πρωτότυπη μουσική του επεισοδίου γράφτηκε σε μέτρο 3/4. Για την εκτέλεση χρησιμοποιήθηκαν δείγματα από το [Salamander Grand Piano του Alexander Holm](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html) με άδεια [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Τα αρχεία MP3 προέρχονται από το [Tone.js](https://tonejs.github.io/audio/salamander/C4.mp3). Έγινε προσαρμογή του ύψους και της διάρκειας των φθόγγων, προσθήκη αντήχησης και μίξη με συνθετικά έγχορδα, καμπανάκια, ήχους γηπέδου και βροχής.

Η φωνή Alex H δημιουργήθηκε με το μοντέλο ElevenLabs v4. Το αρχείο φωνής και τα δείγματα πιάνου περιλαμβάνονται στο ιδιωτικό πακέτο παραγωγής εκτός Git. Η γραμματοσειρά Gentium Plus είναι έργο της SIL International και διατίθεται με την [SIL Open Font License 1.1](../../fonts/Gentium-OFL.txt).

## Εξαγωγή

Από τον φάκελο hxeres-oti του πακέτου παραγωγής, σε Python 3.12 με FFmpeg και libx264, εκτέλεσε

```sh
python -m pip install numpy scipy pillow opencv-python-headless
python make_christmas.py --preview
python make_christmas.py
```

Το αρχείο configs/christmas.json περιλαμβάνει τους χρόνους των λέξεων, τις παύσεις και τη σειρά των πλάνων. Η προεπισκόπηση αποθηκεύεται στο .cache/december.jpg και το βίντεο στο ../videos/hxeres_oti_christmas.mp4. Η διαδικασία χρησιμοποιεί τη λήψη που υπάρχει ήδη στο .cache/xmas/alex.mp3.
