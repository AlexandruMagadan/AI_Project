package svm.tools;

import svm.alg.SVMClassifier;

import java.io.*;
import java.util.*;

/**
 * Clasa BatchTrainer este responsabilă pentru antrenarea în mod automat
 * a unui clasificator SVM pentru fiecare utilizator. 
 * Se folosesc fișierele .txt generate anterior care conțin vectorii HOG și etichetele (+1, -1).
 * <p>
 * Pentru fiecare fișier de antrenament `training_data_[nume].txt`, se antrenează un
 * clasificator individual și se salvează ca fișier `.model`.
 */
public class BatchTrainer {

    /** Directorul cu fișierele txt de antrenament */
    private static final String DATA_DIR = "svm/data";

    /** Directorul unde vor fi salvate modelele antrenate */
    private static final String MODEL_DIR = "svm/models";

    /**
     * Punctul de intrare principal al aplicației.
     * Parcurge toate fișierele de antrenament din `svm/data/`,
     * antrenează clasificatori SVM și salvează rezultatul în `svm/models/`.
     *
     * @param args argumentele liniei de comandă (neutilizate)
     */
    public static void main(String[] args) {
        new File(MODEL_DIR).mkdirs();  // Creează folderul pentru modele, dacă nu există

        File dataFolder = new File(DATA_DIR);
        File[] files = dataFolder.listFiles((dir, name) ->
                name.startsWith("training_data_") && name.endsWith(".txt"));

        if (files == null || files.length == 0) {
            System.err.println("Nu s-au găsit fișiere de antrenament în " + DATA_DIR);
            return;
        }

        for (File file : files) {
            try {
                String filename = file.getName();
                String pseudonim = filename.substring("training_data_".length(), filename.length() - 4);

                System.out.println("───────────────────────────────");
                System.out.println("Antrenez clasificator pentru: " + pseudonim);

                List<double[]> vectors = new ArrayList<>();
                List<Integer> labels = new ArrayList<>();

                // Citește vectorii HOG și etichetele din fișier
                try (BufferedReader br = new BufferedReader(new FileReader(file))) {
                    String line;
                    while ((line = br.readLine()) != null) {
                        String[] tokens = line.trim().split("\\s+");
                        int label = Integer.parseInt(tokens[0]);
                        double[] vector = new double[tokens.length - 1];
                        for (int i = 1; i < tokens.length; i++) {
                            vector[i - 1] = Double.parseDouble(tokens[i]);
                        }
                        labels.add(label);
                        vectors.add(vector);
                    }
                }

                // Antrenează modelul SVM pentru persoana curentă
                SVMClassifier svm = new SVMClassifier();
                svm.setTrainingData(vectors, labels);
                svm.train(vectors, labels);

                // Salvează modelul într-un fișier .model
                File modelFile = new File(MODEL_DIR, pseudonim + ".model");
                svm.saveModelTxt(modelFile.getAbsolutePath());

                // Afișează informații despre model
                System.out.println("------ Detalii model " + pseudonim + " ------");
                System.out.println("C       = " + svm.getC());
                System.out.println("gamma   = " + svm.getGamma());
                System.out.println("coef0   = " + svm.getCoef0());
                System.out.println("SVs     = " + svm.getSupportVectors().size());
                System.out.println("Model salvat în: " + modelFile.getPath());
                System.out.println("--------------------------------------------");

            } catch (Exception e) {
                System.err.println("Eroare la antrenarea pentru fișierul " + file.getName() + ": " + e.getMessage());
                e.printStackTrace();
            }
        }
    }

    /**
     * Metodă auxiliară (neutilizată curent) pentru salvarea manuală a modelului
     * și afișarea detaliilor de depanare.
     *
     * @param svm  clasificatorul SVM de salvat
     * @param name numele asociat modelului
     */
    private static void saveModel(SVMClassifier svm, String name) {
        try {
            System.out.println("[DEBUG] Încep salvare model pentru: " + name);
            System.out.println("[DEBUG] Nr. vectori suport: " + svm.getSupportVectors().size());
            System.out.println("[DEBUG] Nr. coeficienți alpha: " + svm.getSupportAlphas().size());

            // Logica suplimentară poate fi adăugată aici
        } catch (Exception e) {
            System.err.println("Eroare la salvarea modelului:");
            e.printStackTrace();
        }
    }
}
