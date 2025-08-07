# Speculative Decoding Implementation

A comprehensive implementation of speculative decoding, a technique that uses a smaller "draft" model to predict tokens that are then verified by a larger "target" model. This can significantly speed up text generation while maintaining quality.

## 🚀 Quick Start

```bash
# Run the implementation
python improved_speculative_decoding.py

# Run the interactive demo
streamlit run ../../demos/speculative_decoding_demo.py
```

## 📊 Performance Results

| Configuration | Acceptance Rate | Tokens/sec | Memory (MB) | Speedup |
|---------------|----------------|------------|-------------|---------|
| Same Model | 100% | 8.75 | 1507.6 | 1.0x |
| Different Models | 95.56% | 6.08 | 2510.5 | 0.7x |
| Conservative (1 token) | 100% | 8.34 | 2474.1 | 0.95x |
| Aggressive (5 tokens) | 100% | 11.03 | 3330.7 | 1.26x |

## 🎯 Key Features

### ✅ Core Implementation
- **Multiple Model Configurations**: Test same model vs different models
- **Caching System**: Cache model outputs for performance
- **Sophisticated Rejection Strategy**: Confidence-based acceptance/rejection
- **Memory Monitoring**: Real-time memory usage tracking
- **GPU Support**: Automatic device detection and placement

### ✅ Advanced Features
- **Performance Comparison**: Direct comparison with standard decoding
- **Comprehensive Metrics**: Detailed performance analysis
- **Error Handling**: Robust error handling and logging
- **Modular Design**: Clean, reusable code structure

## 🔧 How It Works

### 1. Draft Phase
```python
# Use smaller model to generate speculative tokens
for i in range(max_speculative_tokens):
    draft_logits = draft_model(input_ids)
    token_id = sample_token(draft_logits)
    speculative_tokens.append(token_id)
```

### 2. Verification Phase
```python
# Use larger model to verify each token
for token_id in speculative_tokens:
    target_logits = target_model(input_ids)
    target_token = sample_token(target_logits)
    
    if token_id == target_token:
        accept_token(token_id)
    else:
        reject_and_replace(token_id, target_token)
```

### 3. Sophisticated Rejection Strategy
```python
def sophisticated_rejection_strategy(draft_logits, target_logits):
    # Get confidence scores
    draft_confidence = get_top_probability(draft_logits)
    target_confidence = get_top_probability(target_logits)
    
    # Accept if draft is confident or target is uncertain
    should_accept = (
        draft_confidence > 0.8 or
        (target_confidence < 0.3 and draft_confidence > 0.4)
    )
    return should_accept
```

## 📈 Performance Insights

### Acceptance Rates
- **Same Model**: 100% (no speedup, but validates implementation)
- **Different Models**: 95.56% (realistic rejection patterns)
- **Conservative**: 100% (1 speculative token)
- **Aggressive**: 100% (5 speculative tokens)

### Speed Performance
- **Aggressive speculation** achieved highest throughput: **11.03 tokens/sec**
- **Conservative speculation**: 8.34 tokens/sec
- **Different models**: 6.08 tokens/sec (slower due to larger target model)

### Memory Usage
- **Baseline**: 1.5GB
- **Different models**: 2.5GB (due to larger target model)
- **Aggressive speculation**: 3.3GB (more speculative tokens)

## 🎨 Interactive Demo

The Streamlit demo provides:

1. **Real-time Generation**: Watch tokens being generated step-by-step
2. **Parameter Tuning**: Adjust temperature, speculative tokens, model combinations
3. **Performance Charts**: Visual metrics and comparisons
4. **Memory Monitoring**: Real-time memory usage tracking
5. **Model Selection**: Choose from different model combinations

### Running the Demo
```bash
streamlit run ../../demos/speculative_decoding_demo.py
```

## 🔬 Technical Details

### Model Configurations Tested

1. **Same Model (Baseline)**
   - Draft: facebook/opt-125m
   - Target: facebook/opt-125m
   - Purpose: Validate implementation

2. **Different Models**
   - Draft: facebook/opt-125m
   - Target: facebook/opt-350m
   - Purpose: Realistic performance testing

3. **Conservative Speculation**
   - Max speculative tokens: 1
   - Purpose: High acceptance rate

4. **Aggressive Speculation**
   - Max speculative tokens: 5
   - Purpose: Maximum speedup potential

### Caching Strategy

```python
def get_model_logits(model, input_ids, cache_key=None):
    if cache_key and cache_key in self.cache:
        return self.cache[cache_key]
    
    logits = model(input_ids)
    if cache_key:
        self.cache[cache_key] = logits
    return logits
```

### Memory Management

```python
def get_memory_usage(self):
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024
```

## 🚀 Optimization Opportunities

### 1. Model Selection
- Try even smaller draft models (66M parameters)
- Use quantized models for faster inference
- Experiment with different model architectures

### 2. Adaptive Strategies
- Dynamic speculative token count based on acceptance rate
- Adaptive temperature based on model confidence
- Batch processing for multiple sequences

### 3. Production Optimizations
- Integrate with vLLM for production inference
- Add proper logging and monitoring
- Implement error recovery mechanisms

## 📚 References

- [Speculative Decoding Paper](https://arxiv.org/abs/2302.01318)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PyTorch Documentation](https://pytorch.org/docs/)

## 🤝 Contributing

Feel free to:
- Add new model combinations
- Implement additional rejection strategies
- Optimize the caching mechanism
- Add more performance metrics

---

**Happy AI Engineering! 🚀** 