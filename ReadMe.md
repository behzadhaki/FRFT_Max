# Technical Guides, Documentation and Demos

**Guides**

- [Synthesis Using the Fractional Fourier Transform](https://behzadhaki.com/tutorials/fractional-fourier-transform-frft/): interactive tutorial, from the basics of the Fourier transform to sound synthesis with the FRFT. Start here if you are new to it.
- [Real-Time FRFT for Max and Max for Live](https://behzadhaki.com/works/max/frft/): how the `frft` external works inside `pfft~`, with audio and video demos of α-synthesis, α-processing, α-convolution, α-filtering and α-ring modulation, and a guide to the Max for Live devices.
- [FRFT in the Browser](https://behzadhaki.com/works/web-widgets/frft-in-the-browser/): interactive WebAssembly demos, with instructions for embedding them in your own pages or building your own.

**Paper**

- [Real-Time Fractional Fourier Sound Synthesis and Processing](https://doi.org/10.17743/jaes.2026.0286), Journal of the Audio Engineering Society, 74(10), 2026. See also the [project page](https://cordutie.github.io/projects/frft.html) by Esteban Gutiérrez.


# Installation

### On ARM64 Install libomp (VIA BREW ONLY)

    brew install libomp

### Clone the Max SDK repository
   
     chmod +x clone_maxsdk.sh
    ./clone_maxsdk.sh

### Post Build Verification

    chmod +x verification.sh
    

    # Verify all .mxo bundles in the directory
    ./verification.sh
    
    # Verify a specific bundle
    ./verification.sh frft.mxo
    
    # Enable Gatekeeper check (for distribution on macOS)
    CHECK_GATEKEEPER=1 ./verification.sh
