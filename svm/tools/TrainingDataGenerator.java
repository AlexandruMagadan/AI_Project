package svm.tools;

import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

import java.io.*;
import java.util.*;

/**
 * Clasa responsabilă pentru generarea fișierelor de antrenament (format text)
 * care conțin vectorii HOG și etichetele asociate fiecărui utilizator.
 * Este folosită în procesul de antrenare SVM (one-vs-all).
 */
public class TrainingDataGenerator {

    /** Calea către folderul cu datele brute de imagine organizate pe utilizatori */
    private static final String DATASET_PATH = "svm/data";

    /** Calea către folderul opțional unde pot fi salvate fișierele de antrenament */
    private static final String TRAINING_PATH = "svm/training";

    /**
     * Generează un fișier `.txt` cu vectori HOG pentru un utilizator,
     * etichetând imaginile acelui utilizator cu +1 și restul cu -1.
     *
     * @param targetPerson numele (pseudonimul) persoanei pentru care se generează fișierul
     */
    public static void generateFor(String targetPerson) {
        File dataDir = new File(DATASET_PATH);
        if (!dataDir.exists() || !dataDir.isDirectory()) {
            System.err.println("Folderul svm/data nu există sau nu este un director.");
            return;
        }

        File[] personDirs = dataDir.listFiles(File::isDirectory);
        if (personDirs == null) return;

        String outputFile = DATASET_PATH + "/training_data_" + targetPerson + ".txt";

        try (BufferedWriter writer = new BufferedWriter(new FileWriter(outputFile))) {
            for (File personDir : personDirs) {
                String currentPerson = personDir.getName();

                File[] imageFiles = personDir.listFiles((dir, name) ->
                        name.toLowerCase().endsWith(".jpg") || name.toLowerCase().endsWith(".png"));

                if (imageFiles == null) continue;

                for (File imgFile : imageFiles) {
                    Mat img = Imgcodecs.imread(imgFile.getAbsolutePath());

                    if (img.empty()) {
                        System.err.println("Imagine invalidă: " + imgFile.getName());
                        continue;
                    }

                    // Preprocesare imagine: redimensionare și conversie la grayscale
                    Mat resized = new Mat();
                    Imgproc.resize(img, resized, new Size(128, 128));
                    Mat gray = new Mat();
                    Imgproc.cvtColor(resized, gray, Imgproc.COLOR_BGR2GRAY);

                    // Extrage vector HOG
                    float[] features = HogFeatureExtractor.extract(gray);

                    // Etichetă: +1 dacă este persoana țintă, altfel -1
                    int label = currentPerson.equals(targetPerson) ? +1 : -1;

                    // Scrie vectorul în fișier, format: [eticheta] [v1] [v2] ... [vn]
                    StringBuilder line = new StringBuilder();
                    line.append(label);
                    for (double val : features) {
                        line.append(String.format(" %.3f", val)); // max 3 zecimale
                    }
                    writer.write(line.toString());
                    writer.newLine();
                }
            }

            System.out.println("Fișierul de antrenare a fost generat pentru: " + targetPerson);

        } catch (IOException e) {
            System.err.println("Eroare la scrierea fișierului: " + e.getMessage());
        }
    }

    /**
     * Punctul de intrare pentru generarea automată a datelor de antrenament.
     * Dacă se oferă un argument, va genera doar pentru acel utilizator.
     * În lipsa unui argument, generează pentru toate persoanele.
     *
     * @param args vector de argumente (opțional numele utilizatorului)
     */
    public static void main(String[] args) {
        File dataFolder = new File(DATASET_PATH);
        if (!dataFolder.exists()) {
            System.err.println("Folderul 'svm/data' nu există.");
            return;
        }

        File[] personDirs = dataFolder.listFiles(File::isDirectory);
        if (personDirs == null) return;

        if (args.length > 0) {
            generateFor(args[0]);
        } else {
            for (File person : personDirs) {
                generateFor(person.getName());
            }
        }
    }
}
