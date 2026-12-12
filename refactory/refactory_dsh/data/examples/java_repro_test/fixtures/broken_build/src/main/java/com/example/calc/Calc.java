package com.example.calc;

public final class Calc {
    private Calc() {
    }

    public static int add(int a, int b) {
        Missing.call();
        return a - b;
    }
}
