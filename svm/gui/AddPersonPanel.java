package svm.gui;

import svm.*;
import java.awt.*;
import java.awt.event.*;
import java.awt.image.MemoryImageSource;
import java.io.File;

import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.videoio.VideoCapture;

/**
 * Fereastră pentru adăugarea unei persoane în sistemul de recunoaștere facială.
 * Permite capturarea a 100 de imagini ale unei persoane, care sunt salvate pentru antrenare ulterioară.
 */
public class AddPersonPanel extends Dialog {

    /** Referință către aplicația principală SVM. */
    private SVM svm;

    /** Câmpul unde utilizatorul introduce pseudonimul persoanei. */
    private TextField pseudonimField;

    /** Buton pentru începerea capturii. */
    private Button startButton;

    /** Buton pentru închiderea ferestrei. */
    private Button closeButton;

    /** Etichetă unde este afișată imaginea capturată de la cameră. */
    private Label cameraLabel;

    /** Etichetă pentru progresul capturii. */
    private Label progressLabel;

    /** Flag pentru controlul firei de captură. */
    private volatile boolean capturing = false;

    /**
     * Constructorul clasei.
     *
     * @param svm instanța principală a aplicației
     */
    public AddPersonPanel(SVM svm) {
        super(svm, "Adaugă persoană", false);
        this.svm = svm;

        setLayout(null);
        setBackground(new Color(38, 104, 165));
        setSize(700, 550);
        setLocation((svm.res.width - 700) / 2, (svm.res.height - 550) / 2);
        setResizable(false);

        Label label = new Label("Pseudonim:");
        label.setBounds(30, 50, 100, 25);
        label.setForeground(Color.WHITE);
        add(label);

        pseudonimField = new TextField();
        pseudonimField.setBounds(140, 50, 200, 25);
        add(pseudonimField);

        startButton = new Button("Începe captura");
        startButton.setBounds(360, 50, 150, 25);
        startButton.setBackground(new Color(38, 104, 165));
        startButton.setForeground(Color.white);
        add(startButton);

        closeButton = new Button("Închide");
        closeButton.setBounds(530, 50, 100, 25);
        closeButton.setBackground(new Color(38, 104, 165));
        closeButton.setForeground(Color.white);
        add(closeButton);

        cameraLabel = new Label();
        cameraLabel.setBounds(190, 100, 320, 240);
        cameraLabel.setBackground(Color.DARK_GRAY);
        add(cameraLabel);

        progressLabel = new Label("Imaginea 0 din 100");
        progressLabel.setBounds(250, 360, 200, 25);
        progressLabel.setForeground(Color.WHITE);
        add(progressLabel);

        closeButton.addActionListener(e -> {
            capturing = false;
            setVisible(false);
        });

        startButton.addActionListener(e -> {
            String name = pseudonimField.getText().trim();
            if (name.isEmpty()) return;
            capturing = true;
            startButton.setEnabled(false);
            captureImages(name);
        });

        show();
    }

    /**
     * Inițiază procesul de capturare a imaginilor și salvează fețele detectate într-un director.
     *
     * @param pseudonim numele persoanei pentru care se capturează imaginile
     */
    private void captureImages(String pseudonim) {
        new Thread(() -> {
            VideoCapture camera = new VideoCapture(0);
            if (!camera.isOpened()) {
                System.out.println("Nu s-a putut accesa camera.");
                return;
            }

            int saved = 0;
            Mat frame = new Mat();

            File dir = new File("svm/data/" + pseudonim);
            if (!dir.exists()) dir.mkdirs();

            while (capturing && saved < 100) {
                if (!camera.read(frame)) continue;

                Mat displayFrame = frame.clone();
                MatOfRect faces = svm.faceDetector.detectFaces(frame);

                for (Rect rect : faces.toArray()) {
                    Mat face = new Mat(frame, rect);
                    Imgcodecs.imwrite("svm/data/" + pseudonim + "/" + pseudonim + "_" + String.format("%03d", saved) + ".jpg", face);
                    saved++;

                    final int currentSaved = saved;
                    EventQueue.invokeLater(() -> progressLabel.setText("Imaginea " + currentSaved + " din 100"));

                    Imgproc.rectangle(displayFrame, rect, new Scalar(0, 255, 0), 2);
                    break; // doar o față per cadru
                }

                Imgproc.resize(displayFrame, displayFrame, new Size(320, 240));
                Image image = toImage(displayFrame);

                Graphics g = cameraLabel.getGraphics();
                if (g != null) {
                    g.drawImage(image, 0, 0, cameraLabel.getWidth(), cameraLabel.getHeight(), null);
                }

                try {
                    Thread.sleep(30); // delay pentru FPS
                } catch (InterruptedException ignored) {}
            }

            camera.release();

            EventQueue.invokeLater(() -> {
                Graphics g = cameraLabel.getGraphics();
                if (g != null) {
                    g.clearRect(0, 0, cameraLabel.getWidth(), cameraLabel.getHeight());
                }
                progressLabel.setText("Utilizator înregistrat");
                startButton.setEnabled(true);
            });
        }).start();
    }

    /**
     * Conversie OpenCV Mat în Image pentru afișare.
     *
     * @param mat imaginea Mat de convertit
     * @return imaginea convertită în format AWT
     */
    private Image toImage(Mat mat) {
        Mat converted = new Mat();
        Imgproc.cvtColor(mat, converted, Imgproc.COLOR_BGR2RGB);
        int width = converted.cols();
        int height = converted.rows();
        int channels = converted.channels();
        byte[] source = new byte[width * height * channels];
        converted.get(0, 0, source);

        return Toolkit.getDefaultToolkit().createImage(
                new MemoryImageSource(width, height, convertToPixels(source, width, height), 0, width)
        );
    }

    /**
     * Transformă un array de bytes într-un array de pixeli în format ARGB.
     *
     * @param source array-ul sursă (RGB intercalat)
     * @param width lățimea imaginii
     * @param height înălțimea imaginii
     * @return array-ul de pixeli
     */
    private int[] convertToPixels(byte[] source, int width, int height) {
        int[] pixels = new int[width * height];
        for (int i = 0, j = 0; i < pixels.length; i++) {
            int r = source[j++] & 0xff;
            int g = source[j++] & 0xff;
            int b = source[j++] & 0xff;
            pixels[i] = (0xff << 24) | (r << 16) | (g << 8) | b;
        }
        return pixels;
    }

    /**
     * Suprascrie handlerul de evenimente pentru fereastră.
     *
     * @param e obiectul eveniment
     * @return true dacă evenimentul a fost tratat
     */
    public boolean handleEvent(Event e) {
        if (e.id == Event.WINDOW_DESTROY) {
            dispose();
        }
        return super.handleEvent(e);
    }
}
