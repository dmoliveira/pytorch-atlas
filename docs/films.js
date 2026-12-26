export const films = {
  descent: [
    "Walking down a loss surface",
    [
      "Start on the rim. The height of the point is the loss, a measure of error.",
      "The gradient points uphill. Subtracting a fraction of it moves the model downhill.",
      "Watch the point cross the valley. One coordinate changes sign with each update.",
      "The steps shrink as the gradient approaches zero. Try a learning rate greater than one in the playground.",
    ],
  ],
  kernels: [
    "Why an edge lights up",
    [
      "On a constant patch, the negative and positive weights cancel. The response is zero.",
      "Slide the filter from left to right. Its right column reaches the bright region first.",
      "Each row contributes one. Summing three rows gives an edge response of three.",
      "Once the patch is entirely bright the weights cancel again. Only the transition remains.",
    ],
  ],
  attention: [
    "Reading a causal mask",
    [
      "Read each row as one query. Darker cells carry more weight. Every row sums to one before rounding.",
      "Apply the causal mask. The first token can attend only to itself. Future keys are crossed out.",
      "Raise the temperature. The available keys begin to share the weight more evenly.",
      "Lower it again. The largest allowed score dominates, while blocked keys still receive zero.",
    ],
  ],
  byte_pairs: [
    "From bytes to tokens",
    [
      "Start with one token per byte. The symbol between the words stands for a space.",
      "The first rule merges o and r. It applies twice in this example.",
      "Two more rules extend both copies to four letters. Count the boxes on the newest row.",
      "After four rules each orbit is one token. A fifth rule absorbs the space.",
    ],
  ],
  kernel_map: [
    "Lifting two rings",
    [
      "In the flat view a straight line cannot separate the inner and outer rings.",
      "Give each point a height proportional to its squared distance from the center.",
      "Now a horizontal plane separates the blue points below it from the orange points above.",
      "Move the plane too high and some outer points cross to the wrong side. Look for black rims.",
    ],
  ],
  gcn: [
    "One edge per step",
    [
      "A pulse starts at the first sensor. The other three have no signal.",
      "Each sensor mixes its own value with the messages arriving from its neighbors.",
      "After two rounds only the first three sensors can have a positive value.",
      "In the third round the pulse reaches the fourth sensor. Notice how small that first arrival is.",
    ],
  ],
  posterior: [
    "Recovering a noisy signal",
    [
      "The two curves show the possible observations for two different clean signals.",
      "At zero both origins are equally likely. Their average lies between the clean values.",
      "Move the measurement right. The positive signal becomes the more likely source.",
      "Lower the signal strength. The curves overlap and the estimated value drifts back toward zero.",
    ],
  ],
};
