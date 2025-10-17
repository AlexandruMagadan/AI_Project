package svm.tools;

import org.opencv.objdetect.CascadeClassifier;
import org.opencv.core.Mat;
import org.opencv.core.MatOfRect;

/**
 * Clasa FaceDetector se ocupă cu detectarea fețelor într-o imagine,
 * folosind clasificatorul Haar din OpenCV.
 * <p>
 * Clasificatorul este încărcat la inițializare și poate fi reutilizat pentru multiple imagini.
 * </p>
 */
public class FaceDetector {
    /** Clasificatorul Haar utilizat pentru detectarea fețelor. */
    private CascadeClassifier faceDetector;

    /**
     * Constructor implicit (neutilizat în general).
     * Este necesar doar dacă se dorește inițializarea ulterioară cu `setCascadeClassifier()`.
     */
    public FaceDetector() {}

    /**
     * Constructor care încarcă clasificatorul Haar dintr-un fișier XML.
     *
     * @param cascadePath calea către fișierul .xml (ex: `haarcascade_frontalface_default.xml`)
     */
    public FaceDetector(String cascadePath) {
        faceDetector = new CascadeClassifier(cascadePath);

        if (faceDetector.empty()) {
            System.out.println("Eroare la încărcarea clasificatorului Haar!");
        } else {
            System.out.println("Clasificator Haar încărcat cu succes!");
        }
    }

    /**
     * Detectează fețele într-o imagine OpenCV.
     *
     * @param image imaginea în care se caută fețe (matrice OpenCV)
     * @return un obiect {@link MatOfRect} care conține toate fețele detectate ca dreptunghiuri
     */
    public MatOfRect detectFaces(Mat image) {
        MatOfRect faces = new MatOfRect();
        faceDetector.detectMultiScale(image, faces);
        return faces;
    }

    /**
     * Returnează instanța clasificatorului Haar utilizat.
     *
     * @return obiectul {@link CascadeClassifier} intern
     */
    public CascadeClassifier getFaceDetector() {
        return faceDetector;
    }
}
