#!/bin/sh
mkdir -p out
javac -d out src/Hello.java
java -cp out Hello
