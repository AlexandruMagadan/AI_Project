package svm;

import java.awt.*;
import java.awt.event.*;
import java.io.*;
import java.util.*;
import java.util.List;
import org.opencv.core.*;
import org.opencv.imgproc.*;
import org.opencv.objdetect.*;
import org.opencv.videoio.VideoCapture;
import org.opencv.imgcodecs.Imgcodecs;
import svm.gui.*;
import svm.gui.AddPersonPanel;
import svm.gui.ReviewImagesPanel;
import svm.tools.FaceDetector;
import svm.tools.HogFeatureExtractor;

/**
 * Clasa principală a aplicației. Reprezintă fereastra principală de interacțiune cu utilizatorul,
 * care gestionează meniul, detectorul de fețe, extragerea HOG și fluxul general.
 */
public class SVM extends Frame {

    /** Toolkit-ul sistemului, utilizat pentru a obține dimensiunea ecranului. */
    private Toolkit tool;

    /** Dimensiunea ecranului curent. */
    public Dimension res;

    /** Imagini de resurse: fundal, iconiță etc. */
    private Image bkg, ico, color, calculates;

    /** Bara de meniu a aplicației. */
    private MenuBar menuBar;

    /** Panoul principal al aplicației. */
    private Panel mainPanel;

    /** Panou pentru cameră (recunoaștere facială în timp real). */
    private CameraPanel cameraPanel;

    /** Panou pentru adăugarea unei persoane. */
    private AddPersonPanel addPersonPanel;

    /** Detectorul de fețe (bazat pe clasificator Haar). */
    public FaceDetector faceDetector;

    /** Extragerea vectorilor HOG. */
    public HogFeatureExtractor hogExtractor;

    /** Set de date pentru antrenament. */
    private Map<String, List<Mat>> trainingData;

    /** Mostre negative (fețe necunoscute). */
    private java.util.List<Mat> negativeSamples;

    /** Dimensiunea imaginilor (ex. 128x128). */
    public int imageSize = 128;

    /** Cadre pe secundă pentru cameră. */
    public int fps = 60;

    /**
     * Punctul de intrare al aplicației.
     * @param args Argumente din linia de comandă (neutilizate).
     */
    public static void main(String args[]) {
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
        new SVM();
    }

    /**
     * Constructorul principal care setează fereastra aplicației.
     */
    public SVM() {
        super("Recunoaștere Facială");
        tool = getToolkit();
        res = tool.getScreenSize();
        setIconImage(ico);

        initComponents();
        initDetectors();
        setupMenu();

        addWindowListener(new WindowAdapter() {
            public void windowClosing(WindowEvent e) {
                System.exit(0);
            }
        });

        setResizable(false);
        setBackground(new Color(38, 104, 165));
        resize(res.width, res.height - 40);
        move(0, 0);
        show();
    }

    /**
     * Inițializează componentele interfeței (panoul principal).
     */
    private void initComponents() {
        mainPanel = new Panel(new CardLayout());
        setMenuBar(menuBar);
        add(mainPanel);
    }

    /**
     * Inițializează detectorii și extractorii folosiți în procesul de recunoaștere.
     */
    private void initDetectors() {
        faceDetector = new FaceDetector("svm/res/haarcascade_frontalface_default.xml");
        trainingData = new HashMap<>();
        negativeSamples = new ArrayList<>();
    }

    /**
     * Construiește meniul aplicației și acțiunile aferente.
     */
    public void setupMenu() {
        menuBar = new MenuBar();

        Menu data = new Menu("Date");
        MenuItem editeazaPersoana = new MenuItem("Editează înregistrări");
        MenuItem adaugaPersoana = new MenuItem("Adaugă persoană");
        MenuItem genereazaTxt = new MenuItem("Generează fișiere .txt");

        data.add(editeazaPersoana);
        data.add(adaugaPersoana);
        data.add(genereazaTxt);

        Menu file = new Menu("File");
        file.add("Exit");

        Menu recMenu = new Menu("Recunoaștere facială");
        MenuItem startRecItem = new MenuItem("Pornire recunoaștere");
        recMenu.add(startRecItem);

        menuBar.add(file);
        menuBar.add(data);
        menuBar.add(recMenu);

        setMenuBar(menuBar);
    }

    /**
     * Încarcă imaginile de fundal și alte resurse grafice.
     */
    public void loadImages() {
        try {
            bkg = tool.getImage("res/bkg.jpg");
            ico = tool.getImage("res/ico.png");
            color = tool.getImage("res/color.png");
            calculates = tool.getImage("res/calculates.gif");
        } catch (Throwable e) {
            System.out.println("Eroare la incarcarea imaginilor!");
        }
    }

    /**
     * Capturează imagini pentru o persoană dată și le salvează în directorul dataset/.
     * @param pseudonim Numele utilizatorului.
     * @param count Numărul de imagini de capturat.
     */
    public void captureImagesForPerson(String pseudonim, int count) {
        VideoCapture camera = new VideoCapture(0);
        if (!camera.isOpened()) {
            System.out.println("Nu s-a putut accesa camera.");
            return;
        }

        int saved = 0;
        Mat frame = new Mat();

        File dir = new File("dataset");
        if (!dir.exists()) dir.mkdirs();

        while (saved < count) {
            if (camera.read(frame)) {
                MatOfRect faces = faceDetector.detectFaces(frame);
                for (Rect rect : faces.toArray()) {
                    Mat face = new Mat(frame, rect);
                    Imgcodecs.imwrite("dataset/" + pseudonim + "_" + String.format("%03d", saved) + ".jpg", face);
                    saved++;
                    System.out.println("Salvată imaginea: " + pseudonim + "_" + saved);
                    break; // salvăm doar o față per frame
                }
            }
        }

        camera.release();
        System.out.println("Salvate " + saved + " imagini pentru " + pseudonim);
    }

    /**
     * Gestionează evenimentele de tip meniu (clickuri din meniu).
     * @param e Evenimentul primit.
     * @return true dacă a fost tratat, altfel false.
     */
    public boolean handleEvent(Event e) {
        if (e.id == Event.WINDOW_DESTROY) {
            System.exit(0);
        } else if (e.id == Event.ACTION_EVENT && e.target instanceof MenuItem) {
            if ("Exit".equals(e.arg)) {
                System.exit(0);
            } else if ("Adaugă persoană".equals(e.arg)) {
                new AddPersonPanel(this);
                return true;
            } else if ("Editează înregistrări".equals(e.arg)) {
                new ReviewImagesPanel(this);
                return true;
            } else if ("Generează fișiere .txt".equals(e.arg)) {
                TrainingPanel panel = new TrainingPanel(this);
                panel.setVisible(true);
                return true;
            } else if ("Pornire recunoaștere".equals(e.arg)) {
                cameraPanel = new CameraPanel(this);
                cameraPanel.setVisible(true);
                return true;
            }
        }
        return super.handleEvent(e);
    }
}
