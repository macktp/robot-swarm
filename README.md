# robot-swarm
This repository contains a movelist for the atomsnotelectrons warehouse fulfillment project, the code used to build it, and metrics assessing its performance:
   
- BIG_ORDER_SOLUTION.txt: The target movelist for the given BIG_ORDER.txt file, which finishes in 42074 turns.
- design-notes.txt: A summary of the high-level design of the system.
- development-notes.txt: Various notes on failed attempts during development, edge cases in the simulation, etc.
- results.pdf: The main metrics for the specific BIG_ORDER.txt order list and similar randomly generated scenarios.
- code/warehouse/*.py: Python code to generate the movelist from a configuration file (in the same format as BIG_ORDER.txt, but not necessarily with the same data). It uses Python 3 without any specialized libraries, and it takes about 2-2.5 minutes (wall time or CPU time; they're very close) to run the BIG_ORDER.txt scenario.
- code/run.py: The entry point for the code, which runs the solver on a given order list.
- code/tools/make_random_instance.py: A standalone script to generate random scenarios with randomizable orders, robots, and pallet contents and capacities.
- code/old-version-*/*.py : Previous versions of the code.

To run the solver, the syntax is:

python code/run.py BIG_ORDER.txt --out moves.txt  
    
As directed in the instructions, I've used AI (simply my personal version of Claude) throughout this project in coding, analysis, and debugging. The design decisions, experiments, and conclusions are my own, and I've used no other outside resources in the project.

