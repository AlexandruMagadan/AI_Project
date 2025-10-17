package svm.alg;

import java.io.*;
import java.util.*;

/**
 * Clasa {@code SVMClassifier} implementează un clasificator binar SVM cu antrenare folosind algoritmul SMO (Sequential Minimal Optimization)
 * și kernel sigmoid.
 * <p>
 * Este folosit în recunoașterea facială prin învățare "one-vs-all".
 */
public class SVMClassifier implements Serializable {

    private static final long serialVersionUID = 1L;

    // === Parametri SMO ===

    /** Vectorii alpha - un alpha pentru fiecare eșantion */
    private double[] alphas;

    /** Bias-ul funcției de decizie */
    private double b;

    /** Parametrul de regularizare C */
    private double C = 1.0;

    /** Pragul de toleranță pentru KKT */
    private double tol = 0.001;

    /** Pragul epsilon pentru oprire */
    private double eps = 1e-3;

    // === Parametri kernel sigmoid ===

    /** Parametrul gamma din funcția kernel */
    private double gamma = 0.01;

    /** Parametrul coef0 din funcția kernel */
    private double coef0 = -1.0;

    // === Vectorii suport și datele asociate ===

    private List<double[]> supportVectors = new ArrayList<>();
    private List<Integer> supportLabels = new ArrayList<>();
    private List<Double> supportAlphas = new ArrayList<>();

    /** Setul de antrenament (ne-serializat) */
    private transient List<double[]> Xtrain;

    /** Etichetele de antrenament (ne-serializate) */
    private transient List<Integer> ytrain;

    /**
     * Funcția kernel sigmoid: {@code tanh(gamma * <x, y> + coef0)}
     *
     * @param x vectorul x
     * @param y vectorul y
     * @return rezultatul kernelului
     */
    private double kernel(double[] x, double[] y) {
        double dot = 0.0;
        for (int i = 0; i < x.length; i++) {
            dot += x[i] * y[i];
        }
        return Math.tanh(gamma * dot + coef0);
    }

    /**
     * Prezice eticheta pentru un nou vector de caracteristici.
     *
     * @param x vectorul de test
     * @return +1 sau -1
     */
    public int predict(double[] x) {
        double sum = 0.0;
        for (int i = 0; i < supportVectors.size(); i++) {
            sum += supportAlphas.get(i) * supportLabels.get(i) * kernel(supportVectors.get(i), x);
        }
        sum += b;
        return sum >= 0 ? 1 : -1;
    }

    /**
     * Antrenează clasificatorul folosind algoritmul SMO și datele date.
     *
     * @param X lista de vectori de caracteristici
     * @param y lista de etichete (+1 sau -1)
     */
    public void train(List<double[]> X, List<Integer> y) {
        this.Xtrain = X;
        this.ytrain = y;

        int n = X.size();
        alphas = new double[n];
        b = 0;

        double[] E = new double[n];
        int passes = 0, maxPasses = 5;

        while (passes < maxPasses) {
            int numChangedAlphas = 0;
            for (int i = 0; i < n; i++) {
                E[i] = decision(X.get(i)) - y.get(i);

                if ((y.get(i) * E[i] < -tol && alphas[i] < C) || (y.get(i) * E[i] > tol && alphas[i] > 0)) {
                    int j = i;
                    while (j == i)
                        j = new Random().nextInt(n);

                    double[] xi = X.get(i);
                    double[] xj = X.get(j);
                    double yi = y.get(i);
                    double yj = y.get(j);

                    double alphaIold = alphas[i];
                    double alphaJold = alphas[j];

                    double Ei = E[i];
                    double Ej = decision(xj) - yj;

                    double L, H;
                    if (yi != yj) {
                        L = Math.max(0, alphas[j] - alphas[i]);
                        H = Math.min(C, C + alphas[j] - alphas[i]);
                    } else {
                        L = Math.max(0, alphas[i] + alphas[j] - C);
                        H = Math.min(C, alphas[i] + alphas[j]);
                    }
                    if (L == H) continue;

                    double eta = 2 * kernel(xi, xj) - kernel(xi, xi) - kernel(xj, xj);
                    if (eta >= 0) continue;

                    alphas[j] -= yj * (Ei - Ej) / eta;
                    alphas[j] = clip(alphas[j], L, H);

                    if (Math.abs(alphas[j] - alphaJold) < eps) continue;

                    alphas[i] += yi * yj * (alphaJold - alphas[j]);

                    double b1 = b - Ei
                            - yi * (alphas[i] - alphaIold) * kernel(xi, xi)
                            - yj * (alphas[j] - alphaJold) * kernel(xi, xj);
                    double b2 = b - Ej
                            - yi * (alphas[i] - alphaIold) * kernel(xi, xj)
                            - yj * (alphas[j] - alphaJold) * kernel(xj, xj);

                    if (0 < alphas[i] && alphas[i] < C) b = b1;
                    else if (0 < alphas[j] && alphas[j] < C) b = b2;
                    else b = (b1 + b2) / 2;

                    numChangedAlphas++;
                }
            }
            passes = (numChangedAlphas == 0) ? passes + 1 : 0;
        }

        // Selectează vectorii suport
        for (int i = 0; i < n; i++) {
            if (alphas[i] > 0) {
                supportVectors.add(X.get(i));
                supportLabels.add(y.get(i));
                supportAlphas.add(alphas[i]);
            }
        }
    }

    /**
     * Calculează funcția de decizie f(x) pentru un vector.
     */
    private double decision(double[] x) {
        double sum = 0.0;
        for (int i = 0; i < Xtrain.size(); i++) {
            sum += alphas[i] * ytrain.get(i) * kernel(Xtrain.get(i), x);
        }
        return sum + b;
    }

    /**
     * Reține o valoare între limitele L și H.
     */
    private double clip(double val, double L, double H) {
        return Math.max(L, Math.min(H, val));
    }

    /**
     * Salvează modelul într-un fișier text cu format propriu.
     *
     * @param filename calea fișierului în care se salvează
     * @throws IOException dacă apare o eroare de scriere
     */
    public void saveModelTxt(String filename) throws IOException {
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(filename))) {
            writer.write("# Parametri\n");
            writer.write("b " + b + "\n");
            writer.write("C " + C + "\n");
            writer.write("gamma " + gamma + "\n");
            writer.write("coef0 " + coef0 + "\n");

            writer.write("# SupportVectors\n");
            for (int i = 0; i < supportVectors.size(); i++) {
                writer.write(supportLabels.get(i) + " " + supportAlphas.get(i));
                for (double val : supportVectors.get(i)) {
                    writer.write(String.format(" %.5f", val));
                }
                writer.newLine();
            }
        }
    }

    /**
     * Încarcă un model SVM salvat anterior într-un fișier text.
     *
     * @param filename calea fișierului de unde se încarcă
     * @return instanța de {@code SVMClassifier} restaurată
     * @throws IOException dacă apare o eroare de citire
     */
    public static SVMClassifier loadModelTxt(String filename) throws IOException {
        SVMClassifier model = new SVMClassifier();
        List<double[]> vectors = new ArrayList<>();
        List<Integer> labels = new ArrayList<>();
        List<Double> alphas = new ArrayList<>();

        try (BufferedReader reader = new BufferedReader(new FileReader(filename))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("#") || line.isBlank()) continue;
                String[] parts = line.trim().split("\\s+");
                switch (parts[0]) {
                    case "b": model.b = Double.parseDouble(parts[1]); break;
                    case "C": model.C = Double.parseDouble(parts[1]); break;
                    case "gamma": model.gamma = Double.parseDouble(parts[1]); break;
                    case "coef0": model.coef0 = Double.parseDouble(parts[1]); break;
                    default:
                        int label = Integer.parseInt(parts[0]);
                        double alpha = Double.parseDouble(parts[1]);
                        double[] vector = new double[parts.length - 2];
                        for (int i = 2; i < parts.length; i++) {
                            vector[i - 2] = Double.parseDouble(parts[i]);
                        }
                        vectors.add(vector);
                        labels.add(label);
                        alphas.add(alpha);
                }
            }
        }

        model.supportVectors = vectors;
        model.supportLabels = labels;
        model.supportAlphas = alphas;
        return model;
    }

    /** Setează datele de antrenament (doar în memorie, nu salvate în model). */
    public void setTrainingData(List<double[]> X, List<Integer> y) {
        this.Xtrain = X;
        this.ytrain = y;
    }

    /** @return lista vectorilor suport */
    public List<double[]> getSupportVectors() {
        return new ArrayList<>(this.supportVectors);
    }

    /** @return lista coeficienților alpha ai vectorilor suport */
    public List<Double> getSupportAlphas() {
        return new ArrayList<>(this.supportAlphas);
    }

    /** @return parametrul C */
    public double getC() { return C; }

    /** Setează parametrul C */
    public void setC(double C) { this.C = C; }

    /** @return parametrul gamma */
    public double getGamma() { return gamma; }

    /** Setează parametrul gamma */
    public void setGamma(double gamma) { this.gamma = gamma; }

    /** @return parametrul coef0 */
    public double getCoef0() { return coef0; }

    /** Setează parametrul coef0 */
    public void setCoef0(double coef0) { this.coef0 = coef0; }
}
