# nn-simulation
A 2-dimensional simulation of digital creatures. It uses a process of natural selection to simulate evolution over time, eventually resulting in a superior species.

## Requirements
The simulation involves three files: sim.py, maps.json, and simdata.json. Both maps.json and simdata.json are required in order to save the state of the simulation over time in case of crashes or simply closing the window.

The simulation runs in PyGame, and needs the following libraries to be installed (if not already): sys, pygame, math, time, numpy, random, os, time, sys, json, copy

## Basic Use
The simulation automatically runs upon startup. Pressing the pause button pauses the simulation, and opens up other buttons that control it. Here is a list of what they all do:
* fast - turns off the display of the simulation so it can run faster and more efficiently
* reroll - randomizes the objects on the map
* reset - deletes all neural network data, causes the animals to become completely randomized again (very dangerous)
* respawn - kills all animals, and have the next generation spawn on the spawn pads
* spawner - creates another spawner for animals to spawn on
* loadmap - loads a map by conversing in the python terminal
* savemap - saves the current map
* step - goes through one step of the simulation and then pauses it again (good for debugging)

## Editor Controls
(All while paused) You are able to drag the rectangles around the map to modify the map environment. 
Pressing "e" and then dragging will create a new object. While you are holding down the mouse, you can press space to alternate the type of object created.
Pressing "x" while clicking a square will delete it.

## Graph Display
Pressing "g" (doesn't matter if paused or not) will result in a visualization of the neural network. Clicking any of the nodes will result in a graph with the current node's value highlighted. The node in the bottom left will display all nodes at the same time.

The graphing menu contains a slider, which when dragged changes the horizontal scale of the graph.

Press "h" to return to the display of the neural network, or press "f" to quit the graphing menu entirely.
