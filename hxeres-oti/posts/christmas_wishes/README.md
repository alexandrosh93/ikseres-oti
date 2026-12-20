# Καλά Χριστούγεννα από το Κουπονάκι!

Κάθετη κάρτα 7 δευτερολέπτων με μία ευχή. Το λογότυπο εμφανίζεται όταν ακούγεται το όνομα του Kouponaki.

[Full HD](../../../videos/hxeres_oti_christmas_wishes.mp4) · [Για κινητό](../../../videos/hxeres_oti_christmas_wishes_mobile.mp4) · [Κείμενο ανάρτησης](post.txt)

Το φόντο δημιουργήθηκε με το εργαλείο εικόνας του ChatGPT. Το χιόνι, οι αντανακλάσεις και τα γράμματα σχεδιάζονται κατά την εξαγωγή. Η γραμματοσειρά Gentium Plus διατίθεται με την [άδεια SIL Open Font License](../../fonts/Gentium-OFL.txt).

Η ευχή προέρχεται από το τέλος της υπάρχουσας λήψης Alex H για το χριστουγεννιάτικο ντέρμπι. Το wishes_audio.py συνθέτει την οργανική διασκευή του Jingle Bells του James Lord Pierpont, έργου που ανήκει στο κοινό κτήμα.

Για εξαγωγή από το ιδιωτικό πακέτο παραγωγής χρειάζονται Python, NumPy, SciPy, Pillow, OpenCV, FFmpeg με libx264 και η λήψη .cache/derby-alex.mp3, η οποία μένει εκτός Git. Από τον φάκελο hxeres-oti εκτέλεσε

```sh
python make_christmas_wishes.py --preview
python make_christmas_wishes.py
ffmpeg -i ../videos/hxeres_oti_christmas_wishes.mp4 \
  -vf scale=720:1280:flags=lanczos -c:v libx264 -preset veryfast -crf 19 \
  -maxrate 3300k -bufsize 4400k -threads 4 -pix_fmt yuv420p \
  -c:a aac -b:a 144k -movflags +faststart ../videos/hxeres_oti_christmas_wishes_mobile.mp4
```
