package svm.tools;

import org.opencv.core.Mat;

/**
 * Această clasă oferă funcționalitate pentru extragerea descriptorului HOG (Histogram of Oriented Gradients)
 * dintr-o imagine OpenCV de dimensiune 128x128 pixeli. Acest descriptor este folosit pentru recunoașterea facială.
 */
public class HogFeatureExtractor {

    /** Dimensiunea unei celule (în pixeli) */
    private static final int cellSize = 8;

    /** Dimensiunea unui bloc exprimat în număr de celule */
    private static final int blockSize = 2;

    /** Numărul de bin-uri folosite în histogramă (unghiuri de orientare) */
    private static final int binCount = 9;

    /**
     * Extrage vectorul de trăsături HOG pentru o imagine OpenCV (Mat) de 128x128 pixeli.
     *
     * @param image imaginea de intrare OpenCV (presupusă color sau grayscale)
     * @return vectorul de trăsături HOG de tip float[]
     */
    public static float[] extract(Mat image) {
        float[][] gray = convertToGrayscale(image);
        float[][] magnitude = new float[128][128];
        float[][] angle = new float[128][128];
        computeGradients(gray, magnitude, angle);

        int cellsX = 128 / cellSize;
        int cellsY = 128 / cellSize;

        float[][][] cellHistograms = new float[cellsY][cellsX][binCount];
        buildCellHistograms(magnitude, angle, cellHistograms);

        return normalizeBlocks(cellHistograms);
    }

    /**
     * Conversie imagine OpenCV la matrice grayscale (luminozitate).
     *
     * @param image imaginea de intrare
     * @return matrice 2D grayscale [128][128]
     */
    public static float[][] convertToGrayscale(Mat image) {
        float[][] gray = new float[128][128];
        for (int i = 0; i < 128; i++) {
            for (int j = 0; j < 128; j++) {
                double[] pixel = image.get(i, j);
                if (pixel == null || pixel.length == 0) {
                    gray[i][j] = 0;
                } else if (pixel.length == 1) {
                    gray[i][j] = (float) pixel[0];
                } else if (pixel.length >= 3) {
                    // Conversie BGR la grayscale folosind formula de luminanță
                    gray[i][j] = (float)(0.299 * pixel[2] + 0.587 * pixel[1] + 0.114 * pixel[0]);
                }
            }
        }
        return gray;
    }

    /**
     * Calculează gradientul imaginii folosind o variantă simplificată a operatorului Sobel.
     * Se extrag magnitudinea și unghiul gradientului pentru fiecare pixel.
     *
     * @param gray matrice grayscale a imaginii
     * @param mag matrice rezultat pentru magnitudini
     * @param angle matrice rezultat pentru unghiuri (în grade, [0,180))
     */
    private static void computeGradients(float[][] gray, float[][] mag, float[][] angle) {
        for (int y = 1; y < 127; y++) {
            for (int x = 1; x < 127; x++) {
                float gx = gray[y][x + 1] - gray[y][x - 1];
                float gy = gray[y - 1][x] - gray[y + 1][x];
                mag[y][x] = (float) Math.sqrt(gx * gx + gy * gy);
                angle[y][x] = (float) (Math.toDegrees(Math.atan2(gy, gx)) + 180) % 180;
            }
        }
    }

    /**
     * Construiește histogramele de gradient pentru fiecare celulă 8x8.
     *
     * @param mag matrice cu magnitudini ale gradientului
     * @param angle matrice cu unghiuri ale gradientului
     * @param histograms matrice rezultat: histograma pe bin-uri pentru fiecare celulă
     */
    private static void buildCellHistograms(float[][] mag, float[][] angle, float[][][] histograms) {
        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 128; x++) {
                int cellX = x / cellSize;
                int cellY = y / cellSize;
                float a = angle[y][x];
                float m = mag[y][x];
                int bin = (int)(a / 20) % binCount;
                histograms[cellY][cellX][bin] += m;
            }
        }
    }

    /**
     * Normalizează blocurile (2x2 celule) și concatenează vectorii rezultat într-un singur vector HOG.
     *
     * @param histograms matrice de histograme ale celulelor
     * @return vectorul final HOG normalizat pentru întreaga imagine
     */
    private static float[] normalizeBlocks(float[][][] histograms) {
        int blocksY = histograms.length - 1;
        int blocksX = histograms[0].length - 1;

        int vectorLength = blocksY * blocksX * blockSize * blockSize * binCount;
        float[] features = new float[vectorLength];
        int index = 0;

        for (int y = 0; y < blocksY; y++) {
            for (int x = 0; x < blocksX; x++) {
                float[] block = new float[blockSize * blockSize * binCount];
                int i = 0;
                for (int dy = 0; dy < blockSize; dy++) {
                    for (int dx = 0; dx < blockSize; dx++) {
                        System.arraycopy(histograms[y + dy][x + dx], 0, block, i * binCount, binCount);
                        i++;
                    }
                }

                float norm = 0;
                for (float v : block) norm += v * v;
                norm = (float)Math.sqrt(norm + 1e-6f); // Evită împărțirea la 0
                for (float v : block) {
                    features[index++] = v / norm;
                }
            }
        }

        return features;
    }
}
