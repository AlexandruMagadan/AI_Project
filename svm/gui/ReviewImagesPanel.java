package svm.gui;

import java.awt.*;
import java.awt.event.*;
import java.io.File;
import java.util.Arrays;
import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;

/**
 * Fereastră pentru revizuirea imaginilor capturate ale unei persoane.
 * Permite navigarea printre imagini, ștergerea acestora și afișarea individuală.
 */
public class ReviewImagesPanel extends Dialog {

    /** Selector pentru pseudonimele persoanelor înregistrate. */
    private Choice pseudonimChoice;

    /** Etichetă pentru afișarea imaginii curente. */
    private Label imageLabel;

    /** Buton pentru imaginea anterioară. */
    private Button nextButton, prevButton;

    /** Buton pentru ștergerea imaginii curente. */
    private Button deleteButton;

    /** Buton pentru închiderea ferestrei. */
    private Button closeButton;

    /** Array-ul de imagini încărcate pentru persoana selectată. */
    private File[] images = new File[0];

    /** Indexul imaginii curente afișate. */
    private int currentIndex = 0;

    /**
     * Constructorul clasei.
     *
     * @param owner fereastra principală (Frame-ul aplicației)
     */
    public ReviewImagesPanel(Frame owner) {
        super(owner, "Revizuire imagini", false);
        setSize(700, 500);
        setLayout(null);
        setBackground(new Color(38, 104, 165));
        setLocationRelativeTo(null);

        pseudonimChoice = new Choice();
        pseudonimChoice.setBounds(30, 50, 200, 25);
        loadPseudonims();
        add(pseudonimChoice);

        Button loadButton = new Button("Încarcă");
        loadButton.setBounds(250, 50, 100, 25);
        loadButton.setBackground(new Color(38, 104, 165));
        loadButton.setForeground(Color.WHITE);
        add(loadButton);

        imageLabel = new Label();
        imageLabel.setBounds(200, 100, 320, 240);
        imageLabel.setBackground(Color.DARK_GRAY);
        add(imageLabel);

        prevButton = new Button("◀");
        prevButton.setBounds(100, 200, 50, 25);
        add(prevButton);

        nextButton = new Button("▶");
        nextButton.setBounds(550, 200, 50, 25);
        add(nextButton);

        deleteButton = new Button("Șterge");
        deleteButton.setBounds(300, 360, 100, 25);
        deleteButton.setBackground(new Color(38, 104, 165));
        deleteButton.setForeground(Color.WHITE);
        add(deleteButton);

        closeButton = new Button("Închide");
        closeButton.setBounds(300, 400, 100, 25);
        closeButton.setBackground(new Color(38, 104, 165));
        closeButton.setForeground(Color.WHITE);
        add(closeButton);

        loadButton.addActionListener(e -> loadImages());
        prevButton.addActionListener(e -> showImage(currentIndex - 1));
        nextButton.addActionListener(e -> showImage(currentIndex + 1));
        deleteButton.addActionListener(e -> deleteCurrentImage());
        closeButton.addActionListener(e -> dispose());

        show();
    }

    /**
     * Încarcă toate pseudonimele din directoarele aflate în `svm/data`.
     */
    private void loadPseudonims() {
        File baseDir = new File("svm/data");
        if (baseDir.exists()) {
            File[] dirs = baseDir.listFiles(File::isDirectory);
            if (dirs != null) {
                for (File dir : dirs) {
                    pseudonimChoice.add(dir.getName());
                }
            }
        }
    }

    /**
     * Încarcă imaginile pentru pseudonimul selectat și le sortează.
     */
    private void loadImages() {
        String pseudonim = pseudonimChoice.getSelectedItem();
        File dir = new File("svm/data/" + pseudonim);
        images = dir.listFiles((d, name) -> name.toLowerCase().endsWith(".jpg"));
        if (images != null) {
            Arrays.sort(images);
            currentIndex = 0;
            showImage(currentIndex);
        }
    }

    /**
     * Afișează imaginea de la indexul specificat pe ecran.
     *
     * @param index indexul imaginii din vectorul `images`
     */
    private void showImage(int index) {
        if (images == null || images.length == 0 || index < 0 || index >= images.length) return;
        try {
            currentIndex = index;
            BufferedImage img = ImageIO.read(images[index]);
            Image scaled = img.getScaledInstance(imageLabel.getWidth(), imageLabel.getHeight(), Image.SCALE_SMOOTH);
            Graphics g = imageLabel.getGraphics();
            g.drawImage(scaled, 0, 0, null);
        } catch (Exception ex) {
            ex.printStackTrace();
        }
    }

    /**
     * Șterge imaginea curentă afișată și reîncarcă lista de imagini.
     */
    private void deleteCurrentImage() {
        if (images == null || images.length == 0) return;
        File fileToDelete = images[currentIndex];
        if (fileToDelete.delete()) {
            System.out.println("Imagine ștearsă: " + fileToDelete.getName());
            loadImages(); // Reîncarcă lista și repoziționează indexul
        }
    }
}
