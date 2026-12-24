# Experimental data-collection method

The collection kit in `collection/` is an experimental prototype. It has not been used to produce an official dataset or results under this protocol.

The proposed procedure has six safeguards: blind labeling during collection; verify that an injected fault caused its intended effect; randomize fault time; include healthy controls; derive impact labels from traces; and preserve a hash-linked record of each run. The injection tooling follows common microservice fault-injection practice; the proposed contribution is the collection and evidence protocol. See `collection/kit/README.md` for current implementation limits.
