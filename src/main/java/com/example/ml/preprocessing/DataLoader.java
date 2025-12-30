package com.example.ml.preprocessing;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

import java.io.FileReader;
import java.nio.charset.StandardCharsets;
import java.util.*;

public class DataLoader {

    public record RawData(List<String> headers, List<Map<String, String>> rows) {}

    public static RawData load(String path) throws Exception {
        try (FileReader reader = new FileReader(path, StandardCharsets.UTF_8);
             CSVParser parser = CSVFormat.DEFAULT
                     .withFirstRecordAsHeader()
                     .withTrim()
                     .parse(reader)) {

            List<String> headers = new ArrayList<>(parser.getHeaderMap().keySet());
            List<Map<String, String>> rows = new ArrayList<>();

            for (CSVRecord rec : parser) {
                Map<String, String> row = new HashMap<>();
                for (String h : headers) row.put(h, rec.get(h));
                rows.add(row);
            }

            System.out.println("Loaded: " + path);
            System.out.println("Rows = " + rows.size());
            System.out.println("Columns = " + headers.size());

            return new RawData(headers, rows);
        }
    }
}
