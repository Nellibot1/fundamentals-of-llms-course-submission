# Test explanations

Each student test is kept in its own Python file. This makes the purpose of each test easy to see and allows every test to be run on its own.

## Learning one fixed batch

The learning test in `test_student.py` gives a small model the same two short sequences one hundred times. The expected result is that the loss becomes less than one tenth of its starting value. This shows that the model can calculate gradients and that the optimizer can update its parameters.

This test would catch a missing backward pass, a missing optimizer step, or a loss that is disconnected from the model. It would not show whether the next token targets are shifted correctly. A model could still memorize targets that were constructed in the wrong way.

## GELU

The GELU test in `test_student.py` creates one SiLU model and one GELU model. Both models receive exactly the same weights. Their parameter counts must be equal because changing the activation should not add any parameters. Their logits must be different because GELU and SiLU apply different functions inside the feed forward layer.

This test would catch a configuration option that is ignored, such as always using SiLU even when GELU was requested. It would not prove that the GELU formula itself is correct. Another activation could also change the logits and make this test pass.

## NoPE

The NoPE test in `test_student.py` creates one model with RoPE and one model with NoPE, then gives them the same weights. The models must have the same number of parameters. For a sequence containing only the first position, their outputs must be equal because RoPE does not rotate position zero. For a longer sequence, their outputs must be different because only the RoPE model applies position rotations.

This test would catch an implementation that always applies RoPE and ignores the NoPE setting. It would not prove that NoPE is implemented perfectly. An unrelated operation that changes later positions could also make the outputs different.

## Next token targets

The target test in `test_student.py` uses short sequences with values that are easy to follow by eye. Every target must be the token immediately after the corresponding input token.

This test would catch an off by one error, using the same tokens as both inputs and targets, or removing the wrong end of a sequence. It would not test unusual input shapes or whether tensors stay on a GPU.

## Bug demonstration

For the bug demonstration, `make_targets` was temporarily changed so that the targets were identical to the inputs. This is wrong because a language model should predict the following token, not copy the current token. The target test in `test_student.py` failed because the expected targets were shifted forward by one position. After restoring the correct target shift, the test passed again.

The bug demonstration folder contains the small code change that introduced this mistake, the failing pytest output, and the passing pytest output after the correction. The submitted `train.py` contains the corrected implementation.
