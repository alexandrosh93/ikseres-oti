# Παπά, ντύθου! Πάμε γήπεδο!

Χριστουγεννιάτικη κωμωδία του Kouponaki. Ο γιος ετοιμάζει μια έκπληξη για τον παπά του. Όταν ανοίγουν τους φακέλους τους, ανακαλύπτουν πως αγόρασαν τέσσερα εισιτήρια για το ίδιο ντέρμπι. Τη λύση δίνει η μάνα από την κουζίνα.

Η ιστορία, οι χαρακτήρες και τα εισιτήρια είναι φανταστικά. Η [πρώτη χριστουγεννιάτικη ιστορία](../christmas/README.md) παραμένει διαθέσιμη χωριστά.

## Αρχεία

- [Βίντεο Full HD](../../../videos/hxeres_oti_christmas_derby.mp4) και [βίντεο για κινητό](../../../videos/hxeres_oti_christmas_derby_mobile.mp4). Η διάρκεια είναι 37,2 δευτερόλεπτα σε κάθετη διάταξη 9∶16 με 30 καρέ ανά δευτερόλεπτο.
- [Αφήγηση](script.txt), [ελληνικοί υπότιτλοι](episode.el.srt) και [κείμενο ανάρτησης](post.txt).
- Το [αρχείο ρυθμίσεων](../../configs/christmas_derby.json) περιέχει τις αλλαγές πλάνων και τους χρόνους των λέξεων σε δευτερόλεπτα από την αρχή του βίντεο.

## Εικόνες και ήχος

Τα home.png, family.png και gifts.png περιέχουν δώδεκα πρωτότυπες εικονογραφήσεις που δημιουργήθηκαν με το εργαλείο εικόνας του ChatGPT. Οι κινήσεις της κάμερας, τα εισιτήρια που πέφτουν σε ζευγάρια, η μπάλα, τα κομφετί και οι υπότιτλοι σχεδιάζονται κατά την εξαγωγή. Η τελική κάρτα χρησιμοποιεί το πρότυπο Hybrid του Kouponaki.

Η αφήγηση έγινε με τη φωνή Alex H στο ElevenLabs v4. Η μουσική γράφτηκε σε Σολ μείζονα με μπάσο, πιάνο, καμπανάκια, πνευστά και παλαμάκια. Τα δείγματα του [Salamander Grand Piano](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html) του Alexander Holm χρησιμοποιούνται με την άδεια [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Τα MP3 προέρχονται από το [Tone.js](https://tonejs.github.io/audio/salamander/C4.mp3). Έγινε προσαρμογή του ύψους και της διάρκειας των φθόγγων, προσθήκη αντήχησης και μίξη με συνθετικά όργανα και ηχητικά εφέ.

## Εξαγωγή από το πακέτο παραγωγής

Χρειάζονται Python 3.12, FFmpeg με libx264 και η γραμματοσειρά Noto Color Emoji στη διαδρομή που ορίζει το make_story.py. Το ιδιωτικό πακέτο παραγωγής περιλαμβάνει τα αρχεία φωνής και πιάνου στα .cache/derby-alex.mp3 και .cache/xmas/piano/. Τα συγκεκριμένα αρχεία ήχου μένουν εκτός Git. Από τον φάκελο hxeres-oti εκτέλεσε

```sh
python -m pip install numpy scipy pillow opencv-python-headless
python make_christmas_derby.py --preview
python make_christmas_derby.py
ffmpeg -i ../videos/hxeres_oti_christmas_derby.mp4 \
  -vf scale=720:1280:flags=lanczos -c:v libx264 -preset veryfast -crf 21 \
  -maxrate 2200k -bufsize 2800k -threads 4 -pix_fmt yuv420p \
  -c:a aac -b:a 144k -movflags +faststart ../videos/hxeres_oti_christmas_derby_mobile.mp4
```

Η προεπισκόπηση αποθηκεύεται στο .cache/derby.jpg. Οι επόμενες εξαγωγές χρησιμοποιούν την ίδια λήψη φωνής χωρίς νέα κλήση στο ElevenLabs.
