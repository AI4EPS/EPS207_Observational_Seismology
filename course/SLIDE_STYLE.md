# How EPS 207 slides are made

These rules come from two of Weiqiang Zhu's own lectures, kept as private example decks: *Inverse Problem in Geophysics* (20 slides, 47 clicks) and *Imaging the Earth's Fundamental Structures from the Crust to the Core Using Seismology* (28 slides, 79 clicks). The decks use figures from books and papers, so they are not in this repository.

## The story

- **Open with results and a question.** "How do we get these results?" shows an earthquake map, a velocity model, a hazard model and a line fit, one at a time. The same slide returns at the end as "Now you know how to get these results".
- **Carry one small example all the way.** One earthquake and four stations serve the forward problem, the loss, the gradient and the optimisation. A one-dimensional wave between five stations serves velocity, reflections and tomography.
- **Reuse one diagram.** The loop from parameters θ to observations y first shows only the forward half. The inverse half comes later. The same loop then explains location, tomography and neural networks.
- **Try the simple idea first.** Add up the errors, see that they cancel, then take absolute values or squares. Guess three locations, ask which is better, then show the value of the loss for each.
- **Start from what students know.** An earthquake is a light bulb, tomography is a medical CT scan, seismic refraction is the Snell's law of high school.
- **Say where we are.** The contents slide returns before each part, with the finished parts in grey.

## The clicks

A click adds **one thing**, at the moment the speaker says it. Almost every animation simply appears. Nothing flies or spins.

| What a click does | Example |
|---|---|
| Shows the next result while the earlier ones stay | Four results, then the bracket "Inverse problem" |
| Answers a question just asked | Three guesses, then the loss of each guess |
| Ties a symbol to the picture | θ with an arrow to the earthquake, t with an arrow to the station |
| Takes the next step of a calculation | Backpropagation, one number a click, from the output back to the input |
| Replaces a picture with the next case | A smooth ray pattern, then the same plot with a shadow zone |
| Adds the meaning to a picture | "Reflection phase", then "layer", then "Imaging" |
| Builds a comparison side by side | Inversion on the left, neural network on the right, then the two arrows between them |

Moving pictures (GIFs) are for things that move: a wave passing stations, a guess walking down the loss.

## The slide

- A short title, the picture, and the few words that label it. The sentences are in the speaker notes, written as they are spoken.
- An equation stands beside the picture it describes, with an arrow between them.
- Steps of a derivation run down or across the slide, joined by arrows.
- The source is under each figure.
- The layout stays the same while things are added, so the eye goes to what is new.

## Checklist for a new deck

1. What result opens the lecture, and does it come back at the end?
2. Which one example runs through every slide?
3. For each slide: what does each click add, and which sentence does it go with?
4. Is there a question before each answer?
5. Could a paragraph on the slide move to the notes, or become a picture?
6. Play the whole deck in Present mode and look at every step.
