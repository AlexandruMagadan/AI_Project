package svm.gui;

import svm.*;
import svm.alg.SVMClassifier;

import javax.swing.*;
import java.awt.*;
import java.awt.event.*;
import java.io.File;
import java.util.*;
import java.util.Timer;
import java.util.List;

import org.opencv.core.*;
import org.opencv.core.Point;
import org.opencv.imgproc.Imgproc;
import org.opencv.videoio.VideoCapture;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.core.MatOfByte;
import org.opencv.core.MatOfRect;

/**
 * Fereastră de tip {@code JDialog} care permite recunoașterea facială
 * în timp real folosind clasificatoare SVM antrenate.
 * Această clasă utilizează OpenCV pentru detecția fețelor.
 */
public class CameraPanel extends JDialog {

    /** Referință la aplicația principală. */
    private final SVM app;

    /** Harta cu clasificatoarele SVM pentru fiecare persoană. */
    private final Map<String, SVMClassifier> classifiers = new HashMap<>();

    /** Etichetă pentru afișarea imaginii capturate. */
    private final JLabel imageLabel = new JLabel();

    /** Obiectul care accesează camera video. */
    private VideoCapture camera;

    /** Timer folosit pentru capturi periodice la un anumit FPS. */
    private Timer timer;

    /**
     * Creează o fereastră pentru recunoașterea facială.
     * @param app Referință la instanța principală SVM.
     */
    public CameraPanel(SVM app) {
        super(app, "Recunoaștere facială", false);
        this.app = app;

        setSize(700, 550);
        setLayout(new BorderLayout());
        getContentPane().setBackground(new Color(38, 104, 165));
        setLocationRelativeTo(app);
        setDefaultCloseOperation(DISPOSE_ON_CLOSE);

        add(imageLabel, BorderLayout.CENTER);

        loadClassifiers();
        startCamera();

        addWindowListener(new WindowAdapter() {
            public void windowClosing(WindowEvent e) {
                stopCamera();
            }
        });
    }

    /**
     * Încarcă toate clasificatoarele SVM serializate din folderul {@code svm/models}.
     */
    private void loadClassifiers() {
        File modelDir = new File("svm/models");
        File[] modelFiles = modelDir.listFiles((dir, name) -> name.endsWith(".model"));
        if (modelFiles != null) {
            for (File file : modelFiles) {
                try {
                    SVMClassifier clf = SVMClassifier.loadModelTxt(file.getAbsolutePath());
                    String name = file.getName().replace(".model", "");
                    classifiers.put(name, clf);
                    System.out.println("Model încărcat: " + name);
                } catch (Exception e) {
                    System.err.println("Eroare la încărcarea modelului " + file.getName());
                    e.printStackTrace();
                }
            }
        }
    }

    /**
     * Inițializează camera și pornește un timer care preia imagini la fiecare frame.
     * Imaginea este procesată pentru recunoașterea facială.
     */
    private void startCamera() {
        camera = new VideoCapture(0);
        if (!camera.isOpened()) {
            JOptionPane.showMessageDialog(this, "Nu se poate accesa camera.", "Eroare", JOptionPane.ERROR_MESSAGE);
            return;
        }

        timer = new Timer();
        timer.scheduleAtFixedRate(new TimerTask() {
            public void run() {
                Mat frame = new Mat();
                if (camera.read(frame)) {
                    recognizeFaces(frame);
                    Image img = matToImage(frame);
                    if (img != null) {
                        ImageIcon icon = new ImageIcon(img);
                        imageLabel.setIcon(icon);
                    }
                }
            }
        }, 0, 1000 / app.fps);
    }

    /**
     * Detectează fețele dintr-un cadru și recunoaște persoana folosind clasificatoarele SVM.
     * @param frame cadrul video curent capturat de la cameră.
     */
    private void recognizeFaces(Mat frame) {
        MatOfRect faceRects = app.faceDetector.detectFaces(frame);
        List<Rect> faces = faceRects.toList();

        for (Rect face : faces) {
            Imgproc.rectangle(frame, face.tl(), face.br(), new Scalar(0, 255, 0), 2);
            Mat faceROI = new Mat(frame, face);
            Imgproc.resize(faceROI, faceROI, new Size(app.imageSize, app.imageSize));

            float[] hog = app.hogExtractor.extract(faceROI);
            double[] hogDouble = new double[hog.length];
            for (int i = 0; i < hog.length; i++) hogDouble[i] = hog[i];

            String name = null;
            for (Map.Entry<String, SVMClassifier> entry : classifiers.entrySet()) {
                if (entry.getValue().predict(hogDouble) == 1) {
                    name = entry.getKey();
                    break;
                }
            }

            if (name != null) {
                Imgproc.putText(frame, name, new Point(face.x, face.y - 10),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 0.9, new Scalar(0, 255, 0), 2);
            }
        }
    }

    /**
     * Convertește un obiect {@code Mat} (OpenCV) într-o imagine Java AWT.
     * @param mat cadrul original OpenCV.
     * @return obiect de tip {@code Image} convertit.
     */
    private Image matToImage(Mat mat) {
        MatOfByte mob = new MatOfByte();
        Imgcodecs.imencode(".jpg", mat, mob);
        byte[] bytes = mob.toArray();
        return Toolkit.getDefaultToolkit().createImage(bytes);
    }

    /**
     * Oprește camera și timerul când fereastra este închisă.
     */
    private void stopCamera() {
        if (timer != null) timer.cancel();
        if (camera != null && camera.isOpened()) camera.release();
    }
}
