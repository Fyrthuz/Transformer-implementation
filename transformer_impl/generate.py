import torch


def generate_text(
    model,
    tokenizer,
    prompt,
    max_chars=500,
    temperature=0.7,
    device='cpu',
    use_cache=True,
    top_k=None,
    top_p=None,
    repetition_penalty=1.0,
    num_loops=None,
):
    model.eval()
    context_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([context_ids], device=device)

    print(f"--- Generating from: '{prompt}' ---")

    with torch.no_grad():
        generated = model.generate(
            input_tensor,
            max_new_tokens=max_chars,
            temperature=temperature,
            device=device,
            use_cache=use_cache,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            num_loops=num_loops,
        )
        new_tokens = generated[0, input_tensor.size(1):].tolist()
        print(tokenizer.decode(new_tokens), end='', flush=True)

    print("\n\n--- End of generated text ---")
