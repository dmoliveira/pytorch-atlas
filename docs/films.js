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
};
