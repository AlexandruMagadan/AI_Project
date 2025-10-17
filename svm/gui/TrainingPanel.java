package svm.gui;

import svm.*;
import svm.tools.TrainingDataGenerator;
import svm.tools.BatchTrainer;
import javax.swing.*;
import java.awt.*;
import java.io.File;

/**
 * Fereastră pentru generarea datelor de antrenament și antrenarea modelelor SVM.
 * Oferă două opțiuni: generarea fișierelor .txt și generarea completă (txt + modele serializate).
 */
public class TrainingPanel extends JDialog {
    private JLabel statusLabel;
    private JProgressBar progressBar;
    private int totalUsers;
    private int currentProgress;

    /**
     * Constructor pentru crearea ferestrei de generare.
     *
     * @param owner fereastra principală (părinte)
     */
    public TrainingPanel(Frame owner) {
        super(owner, "Generare date antrenament", true);
        setSize(700, 550);
        setLayout(null);
        getContentPane().setBackground(new Color(38, 104, 165));
        setLocationRelativeTo(owner);
        setDefaultCloseOperation(DISPOSE_ON_CLOSE);
        initComponents();
    }

    /**
     * Inițializează componentele UI: etichete, butoane și bara de progres.
     */
    private void initComponents() {
        JLabel titleLabel = new JLabel("Generare date antrenament");
        titleLabel.setBounds(50, 30, 600, 30);
        titleLabel.setFont(new Font("Arial", Font.BOLD, 16));
        titleLabel.setForeground(Color.WHITE);
        add(titleLabel);

        statusLabel = new JLabel("Selectați operația dorită...");
        statusLabel.setBounds(50, 80, 600, 25);
        statusLabel.setForeground(Color.WHITE);
        add(statusLabel);

        progressBar = new JProgressBar();
        progressBar.setBounds(50, 120, 600, 25);
        progressBar.setMinimum(0);
        progressBar.setMaximum(100);
        progressBar.setStringPainted(true);
        add(progressBar);

        JButton generateTxtButton = new JButton("Generează fișiere .txt");
        generateTxtButton.setBounds(150, 180, 200, 40);
        generateTxtButton.setBackground(new Color(46, 125, 50));
        generateTxtButton.setForeground(Color.WHITE);
        generateTxtButton.setFont(new Font("Arial", Font.BOLD, 14));
        generateTxtButton.addActionListener(e -> startTextGenerationProcess());
        add(generateTxtButton);

        JButton generateAllButton = new JButton("Generează tot (txt + model)");
        generateAllButton.setBounds(150, 240, 200, 40);
        generateAllButton.setBackground(new Color(0, 150, 136));
        generateAllButton.setForeground(Color.WHITE);
        generateAllButton.setFont(new Font("Arial", Font.BOLD, 14));
        generateAllButton.addActionListener(e -> startFullTrainingProcess());
        add(generateAllButton);

        JButton closeButton = new JButton("Închide");
        closeButton.setBounds(150, 300, 200, 40);
        closeButton.setBackground(new Color(198, 40, 40));
        closeButton.setForeground(Color.WHITE);
        closeButton.setFont(new Font("Arial", Font.BOLD, 14));
        closeButton.addActionListener(e -> dispose());
        add(closeButton);
    }

    /**
     * Pornește procesul de generare a fișierelor .txt pentru fiecare persoană.
     * Fiecare fișier conține vectorii HOG și etichetele corespunzătoare.
     */
    private void startTextGenerationProcess() {
        new Thread(() -> {
            File dataDir = new File("svm/data");
            String[] userFolders = dataDir.list((dir, name) -> new File(dir, name).isDirectory());
            if (userFolders == null) {
                showError("Nu există foldere în svm/data.");
                return;
            }

            totalUsers = userFolders.length;
            currentProgress = 0;

            for (String personName : userFolders) {
                TrainingDataGenerator.generateFor(personName);
                currentProgress++;
                int progressPercent = (int) (((double) currentProgress / totalUsers) * 100);
                updateProgress(progressPercent, "Generat fișier txt: " + personName + ".txt");
            }

            updateProgress(100, "Toate fișierele .txt au fost generate!");
        }).start();
    }

    /**
     * Pornește întregul proces: generare .txt + antrenare SVM + salvare modele.
     * Pentru fiecare persoană se antrenează un clasificator (One-vs-All).
     */
    private void startFullTrainingProcess() {
        new Thread(() -> {
            File dataDir = new File("svm/data");
            String[] userFolders = dataDir.list((dir, name) -> new File(dir, name).isDirectory());
            if (userFolders == null) {
                showError("Nu există foldere în svm/data.");
                return;
            }

            totalUsers = userFolders.length * 2;
            currentProgress = 0;

            for (String personName : userFolders) {
                TrainingDataGenerator.generateFor(personName);
                currentProgress++;
                int progressPercent = (int) (((double) currentProgress / totalUsers) * 100);
                updateProgress(progressPercent, "Generat fișier txt: " + personName + ".txt");
            }

            updateProgress(50, "Începe generarea modelelor...");
            BatchTrainer.main(new String[0]);  // Antrenează modelele și le salvează
            currentProgress = totalUsers;

            updateProgress(100, "Toate fișierele și modelele au fost generate!");
        }).start();
    }

    /**
     * Actualizează bara de progres și mesajul de stare.
     *
     * @param percent procentul de progres (0-100)
     * @param message mesajul care apare în eticheta de stare
     */
    private void updateProgress(int percent, String message) {
        EventQueue.invokeLater(() -> {
            progressBar.setValue(percent);
            statusLabel.setText(message);
        });
    }

    /**
     * Afișează un mesaj de eroare în statusLabel.
     *
     * @param message mesajul de eroare
     */
    private void showError(String message) {
        EventQueue.invokeLater(() -> {
            statusLabel.setText("Eroare: " + message);
        });
    }
}
