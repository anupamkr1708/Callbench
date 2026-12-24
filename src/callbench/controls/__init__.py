"""Mutation controls and demo meta-tests: a harness that sits outside the agent and release code.

It starts defective controllers only in subprocesses with their own temporary CB_HOME, and may
read the scorer to verify persisted state. Release, agent and p05 modules never import it.

Provenance: new in P06.
"""
