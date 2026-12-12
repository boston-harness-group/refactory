package com.example.calc;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class CalcTest {
    @Test
    void addZero() {
        assertEquals(0, Calc.add(0, 0));
    }
}
