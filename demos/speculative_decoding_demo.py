#!/usr/bin/env python3
"""
Interactive Speculative Decoding Demo

A Streamlit-based demo that visualizes speculative decoding in real-time,
showing the process, performance metrics, and allowing parameter tuning.
"""

import streamlit as st
import sys
import os
import time
import torch
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from collections import defaultdict
import psutil
import threading
import queue
import json

# Add the examples directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'examples', 'speculative_decoding'))

# Import our speculative decoder
from improved_speculative_decoding import ImprovedSpeculativeDecoder

# Page configuration
st.set_page_config(
    page_title="Speculative Decoding Demo",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .text-box {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        font-family: 'Courier New', monospace;
        font-size: 1.1rem;
        line-height: 1.6;
        min-height: 200px;
        border: 2px solid #dee2e6;
        color: #333333;
        overflow-y: auto;
        max-height: 400px;
    }
    .text-box-title {
        font-weight: bold;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
        color: #495057;
    }
    .accepted-token {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 0.1rem 0.2rem;
        border-radius: 0.2rem;
        margin: 0.05rem;
        display: inline;
        font-weight: bold;
    }
    .rejected-token {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 0.1rem 0.2rem;
        border-radius: 0.2rem;
        margin: 0.05rem;
        display: inline;
        text-decoration: line-through;
        font-weight: bold;
    }
    .replacement-token {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 0.1rem 0.2rem;
        border-radius: 0.2rem;
        margin: 0.05rem;
        display: inline;
        font-weight: bold;
    }
    .draft-token {
        background-color: #e2e3e5;
        border: 1px solid #d6d8db;
        color: #383d41;
        padding: 0.1rem 0.2rem;
        border-radius: 0.2rem;
        margin: 0.05rem;
        display: inline;
    }
    .target-token {
        background-color: #cce5ff;
        border: 1px solid #b8daff;
        color: #004085;
        padding: 0.1rem 0.2rem;
        border-radius: 0.2rem;
        margin: 0.05rem;
        display: inline;
    }
    .comparison-container {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .real-time-metrics {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #17a2b8;
    }
    .generation-button {
        background-color: #007bff;
        color: white;
        padding: 0.75rem 1.5rem;
        border: none;
        border-radius: 0.5rem;
        font-size: 1.1rem;
        font-weight: bold;
        cursor: pointer;
        width: 100%;
    }
    .generation-button:hover {
        background-color: #0056b3;
    }
    .token-step {
        margin: 0.2rem 0;
        padding: 0.5rem;
        border-radius: 0.3rem;
        background-color: #f8f9fa;
        border-left: 3px solid #007bff;
    }
    .step-number {
        font-weight: bold;
        color: #007bff;
    }
    .token-info {
        font-size: 0.9rem;
        color: #666;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'results_history' not in st.session_state:
        st.session_state.results_history = []
    if 'decoder' not in st.session_state:
        st.session_state.decoder = None
    if 'speculative_text' not in st.session_state:
        st.session_state.speculative_text = ""
    if 'target_text' not in st.session_state:
        st.session_state.target_text = ""
    if 'is_generating' not in st.session_state:
        st.session_state.is_generating = False
    if 'generation_start_time' not in st.session_state:
        st.session_state.generation_start_time = None
    if 'speculative_metrics' not in st.session_state:
        st.session_state.speculative_metrics = {}
    if 'target_metrics' not in st.session_state:
        st.session_state.target_metrics = {}
    if 'token_steps' not in st.session_state:
        st.session_state.token_steps = []
    if 'current_step' not in st.session_state:
        st.session_state.current_step = 0

def create_performance_chart(results_history):
    """Create a performance comparison chart"""
    if not results_history:
        return go.Figure()
    
    # Ensure we have the required columns
    df = pd.DataFrame(results_history)
    
    # Create default values for missing columns
    if 'tokens_per_second' not in df.columns:
        df['tokens_per_second'] = 0
    if 'acceptance_rate' not in df.columns:
        df['acceptance_rate'] = 0
    if 'memory_usage_mb' not in df.columns:
        df['memory_usage_mb'] = 0
    if 'generation_time' not in df.columns:
        df['generation_time'] = 0
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Tokens per Second', 'Acceptance Rate', 'Memory Usage (MB)', 'Generation Time (s)'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Tokens per second
    fig.add_trace(
        go.Scatter(x=df.index, y=df['tokens_per_second'], 
                  mode='lines+markers', name='Tokens/sec', line=dict(color='#1f77b4')),
        row=1, col=1
    )
    
    # Acceptance rate
    fig.add_trace(
        go.Scatter(x=df.index, y=df['acceptance_rate'], 
                  mode='lines+markers', name='Acceptance Rate', line=dict(color='#ff7f0e')),
        row=1, col=2
    )
    
    # Memory usage
    fig.add_trace(
        go.Scatter(x=df.index, y=df['memory_usage_mb'], 
                  mode='lines+markers', name='Memory (MB)', line=dict(color='#2ca02c')),
        row=2, col=1
    )
    
    # Generation time
    fig.add_trace(
        go.Scatter(x=df.index, y=df['generation_time'], 
                  mode='lines+markers', name='Time (s)', line=dict(color='#d62728')),
        row=2, col=2
    )
    
    fig.update_layout(height=600, showlegend=True, title_text="Performance Metrics Over Time")
    return fig

def create_speedup_comparison_chart(speculative_metrics, target_metrics):
    """Create a chart comparing speculative vs target decoding"""
    if not speculative_metrics or not target_metrics:
        return go.Figure()
    
    metrics = ['Generation Time (s)', 'Tokens per Second', 'Memory Usage (MB)']
    speculative_values = [
        speculative_metrics.get('generation_time', 0),
        speculative_metrics.get('tokens_per_second', 0),
        speculative_metrics.get('memory_usage_mb', 0)
    ]
    target_values = [
        target_metrics.get('generation_time', 0),
        target_metrics.get('tokens_per_second', 0),
        target_metrics.get('memory_usage_mb', 0)
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Speculative Decoding',
        x=metrics,
        y=speculative_values,
        marker_color='#1f77b4'
    ))
    
    fig.add_trace(go.Bar(
        name='Target Model Only',
        x=metrics,
        y=target_values,
        marker_color='#ff7f0e'
    ))
    
    fig.update_layout(
        title="Speculative vs Target Model Performance",
        barmode='group',
        height=400
    )
    
    return fig

def display_real_time_text():
    """Display real-time text generation in two text boxes"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="text-box-title">🎯 Speculative Decoding (Draft + Target)</div>', unsafe_allow_html=True)
        speculative_display = st.session_state.speculative_text if st.session_state.speculative_text else "Waiting for generation..."
        st.markdown(f'<div class="text-box">{speculative_display}</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="text-box-title">📝 Target Model Only</div>', unsafe_allow_html=True)
        target_display = st.session_state.target_text if st.session_state.target_text else "Waiting for generation..."
        st.markdown(f'<div class="text-box">{target_display}</div>', unsafe_allow_html=True)

def display_token_steps():
    """Display detailed token generation steps"""
    if not st.session_state.token_steps:
        return
    
    st.subheader("🔍 Token Generation Steps")
    
    for i, step in enumerate(st.session_state.token_steps):
        with st.expander(f"Step {i+1}: {len(step['tokens'])} tokens"):
            for j, token_info in enumerate(step['tokens']):
                status_color = "green" if token_info['status'] == 'accepted' else "red"
                st.markdown(f"""
                <div class="token-step">
                    <span class="step-number">Token {j+1}:</span>
                    <span class="token-info">
                        Draft: <span class="draft-token">{token_info['draft_token']}</span>
                        Target: <span class="target-token">{token_info['target_token']}</span>
                        Status: <span style="color: {status_color}; font-weight: bold;">{token_info['status'].upper()}</span>
                        (Draft conf: {token_info['draft_confidence']:.3f}, Target conf: {token_info['target_confidence']:.3f})
                    </span>
                </div>
                """, unsafe_allow_html=True)

def display_real_time_metrics():
    """Display real-time performance metrics"""
    if not st.session_state.is_generating:
        return
    
    elapsed_time = time.time() - st.session_state.generation_start_time
    
    st.markdown('<div class="real-time-metrics">', unsafe_allow_html=True)
    st.subheader("📊 Real-Time Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Elapsed Time", f"{elapsed_time:.2f}s")
    
    with col2:
        speculative_tokens = len(st.session_state.speculative_text.split()) if st.session_state.speculative_text else 0
        st.metric("Speculative Tokens", speculative_tokens)
    
    with col3:
        target_tokens = len(st.session_state.target_text.split()) if st.session_state.target_text else 0
        st.metric("Target Tokens", target_tokens)
    
    with col4:
        if elapsed_time > 0:
            speculative_tps = speculative_tokens / elapsed_time
            target_tps = target_tokens / elapsed_time
            speedup = target_tps / speculative_tps if speculative_tps > 0 else 0
            st.metric("Speedup", f"{speedup:.2f}x")
    
    st.markdown('</div>', unsafe_allow_html=True)

def create_enhanced_speculative_decoder():
    """Create an enhanced speculative decoder with real-time text generation"""
    class EnhancedSpeculativeDecoder(ImprovedSpeculativeDecoder):
        def speculative_decode(self, prompt, max_new_tokens=20, temperature=0.7):
            """Enhanced speculative decoding with real-time text generation"""
            print(f"\n🚀 Starting enhanced speculative decoding...")
            print(f"Prompt: {prompt}")
            print(f"Max new tokens: {max_new_tokens}")
            print(f"Max speculative tokens: {self.max_speculative_tokens}")
            print(f"Using cache: {self.use_cache}")
            
            # Initialize real-time tracking
            st.session_state.speculative_text = prompt
            st.session_state.target_text = prompt
            st.session_state.generation_start_time = time.time()
            st.session_state.is_generating = True
            st.session_state.token_steps = []
            st.session_state.current_step = 0
            
            # Track detailed results
            detailed_results = {
                'token_steps': [],
                'prompt': prompt,
                'config': {
                    'max_new_tokens': max_new_tokens,
                    'temperature': temperature,
                    'max_speculative_tokens': self.max_speculative_tokens
                }
            }
            
            # Tokenize input
            input_ids = self.draft_tokenizer.encode(prompt, return_tensors="pt")
            target_input_ids = self.target_tokenizer.encode(prompt, return_tensors="pt")
            
            generated_tokens = []
            total_accepted = 0
            total_generated = 0
            total_rejections = 0
            start_time = time.time()
            
            for step in range(max_new_tokens):
                # Step 1: Use draft model to generate speculative tokens
                draft_input_ids = input_ids.clone()
                speculative_tokens = []
                speculative_logits = []
                
                step_tokens = []
                
                for i in range(self.max_speculative_tokens):
                    cache_key = f"draft_{hash(str(draft_input_ids.tolist()))}"
                    draft_logits = self.get_model_logits(self.draft_model, self.draft_tokenizer, draft_input_ids, cache_key)
                    token_id = self.sample_token(draft_logits, temperature)
                    speculative_tokens.append(token_id)
                    speculative_logits.append(draft_logits)
                    draft_input_ids = torch.cat([draft_input_ids, token_id], dim=1)
                
                # Step 2: Use target model to verify speculative tokens
                target_input_ids_current = target_input_ids.clone()
                accepted_tokens = []
                
                for i, (token_id, draft_logits) in enumerate(zip(speculative_tokens, speculative_logits)):
                    # Get target model's prediction for this position
                    cache_key = f"target_{hash(str(target_input_ids_current.tolist()))}"
                    target_logits = self.get_model_logits(self.target_model, self.target_tokenizer, target_input_ids_current, cache_key)
                    
                    # Use sophisticated rejection strategy
                    should_accept, draft_conf, target_conf = self.sophisticated_rejection_strategy(
                        draft_logits, target_logits, temperature
                    )
                    
                    # Get token texts
                    draft_token_text = self.draft_tokenizer.decode([token_id.item()], skip_special_tokens=True)
                    target_token_id = self.sample_token(target_logits, temperature)
                    target_token_text = self.target_tokenizer.decode([target_token_id.item()], skip_special_tokens=True)
                    
                    token_info = {
                        'draft_token': draft_token_text,
                        'target_token': target_token_text,
                        'draft_confidence': draft_conf,
                        'target_confidence': target_conf,
                        'status': 'accepted' if should_accept else 'rejected'
                    }
                    step_tokens.append(token_info)
                    
                    if should_accept:
                        accepted_tokens.append(token_id)
                        target_input_ids_current = torch.cat([target_input_ids_current, token_id], dim=1)
                        
                        # Add accepted token to speculative text
                        st.session_state.speculative_text += f'<span class="accepted-token">{draft_token_text}</span>'
                    else:
                        # Rejection: use target model's prediction instead
                        accepted_tokens.append(target_token_id)
                        target_input_ids_current = torch.cat([target_input_ids_current, target_token_id], dim=1)
                        total_rejections += 1
                        
                        # Add rejected token and replacement to speculative text
                        st.session_state.speculative_text += f'<span class="rejected-token">{draft_token_text}</span><span class="replacement-token">{target_token_text}</span>'
                        break
                
                # Store step information
                st.session_state.token_steps.append({
                    'step': step + 1,
                    'tokens': step_tokens,
                    'accepted_count': len(accepted_tokens)
                })
                
                detailed_results['token_steps'].append({
                    'step': step + 1,
                    'tokens': step_tokens,
                    'accepted_count': len(accepted_tokens)
                })
                
                # Step 3: Update input sequences
                for token_id in accepted_tokens:
                    input_ids = torch.cat([input_ids, token_id], dim=1)
                    target_input_ids = torch.cat([target_input_ids, token_id], dim=1)
                    generated_tokens.append(token_id.item())
                
                total_accepted += len(accepted_tokens)
                total_generated += len(speculative_tokens)
                
                # Add delay for visualization
                time.sleep(0.1)
                
                # Check for end of sequence
                if len(accepted_tokens) > 0 and accepted_tokens[-1].item() == self.draft_tokenizer.eos_token_id:
                    break
            
            end_time = time.time()
            generation_time = end_time - start_time
            
            # Mark generation as complete
            st.session_state.is_generating = False
            
            # Decode the generated text
            generated_text = self.draft_tokenizer.decode(input_ids[0], skip_special_tokens=True)
            
            # Calculate metrics
            acceptance_rate = total_accepted / total_generated if total_generated > 0 else 0
            tokens_per_second = total_accepted / generation_time if generation_time > 0 else 0
            final_memory = self.get_memory_usage()
            memory_increase = final_memory - self.get_memory_usage()
            
            result = {
                'generated_text': generated_text,
                'total_accepted': total_accepted,
                'total_generated': total_generated,
                'total_rejections': total_rejections,
                'acceptance_rate': acceptance_rate,
                'generation_time': generation_time,
                'tokens_per_second': tokens_per_second,
                'memory_usage_mb': final_memory,
                'memory_increase_mb': memory_increase
            }
            
            # Store metrics
            st.session_state.speculative_metrics = result
            
            return result
    
    return EnhancedSpeculativeDecoder

def run_target_model_generation(prompt, config):
    """Run target model generation for comparison"""
    try:
        with st.spinner("Running target model generation..."):
            # Initialize decoder if not already done
            if st.session_state.decoder is None:
                st.session_state.decoder = ImprovedSpeculativeDecoder(
                    draft_model_name=config['draft_model'],
                    target_model_name=config['target_model'],
                    max_speculative_tokens=config['max_speculative_tokens'],
                    use_cache=config['use_cache']
                )
            
            start_time = time.time()
            
            # Run target model generation
            result = st.session_state.decoder.standard_decode(
                prompt=prompt,
                max_new_tokens=config['max_new_tokens'],
                temperature=config['temperature']
            )
            
            end_time = time.time()
            
            # Update target text in real-time
            st.session_state.target_text = result['generated_text']
            
            # Store target metrics
            st.session_state.target_metrics = result
            
            return result
    
    except Exception as e:
        st.error(f"Error during target model generation: {str(e)}")
        return None

def main():
    """Main demo function"""
    st.markdown('<h1 class="main-header">🚀 Speculative Decoding Demo</h1>', unsafe_allow_html=True)
    
    initialize_session_state()
    
    # Sidebar for configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Model selection
    st.sidebar.subheader("Model Configuration")
    model_config = st.sidebar.selectbox(
        "Model Combination",
        [
            {"name": "Same Model (Baseline)", "draft": "facebook/opt-125m", "target": "facebook/opt-125m"},
            {"name": "Different Models", "draft": "facebook/opt-125m", "target": "facebook/opt-350m"},
            {"name": "Conservative", "draft": "facebook/opt-125m", "target": "facebook/opt-125m"},
            {"name": "Aggressive", "draft": "facebook/opt-125m", "target": "facebook/opt-125m"}
        ],
        format_func=lambda x: x["name"]
    )
    
    # Parameters
    st.sidebar.subheader("Generation Parameters")
    temperature = st.sidebar.slider("Temperature", 0.1, 2.0, 0.7, 0.1)
    max_new_tokens = st.sidebar.slider("Max New Tokens", 5, 50, 15, 5)
    max_speculative_tokens = st.sidebar.slider("Max Speculative Tokens", 1, 10, 3, 1)
    use_cache = st.sidebar.checkbox("Use Cache", value=True)
    
    # Prompt input
    st.sidebar.subheader("Input")
    prompt = st.sidebar.text_area("Prompt", value="The future of AI is", height=100)
    
    # Configuration dictionary
    config = {
        'draft_model': model_config['draft'],
        'target_model': model_config['target'],
        'max_speculative_tokens': max_speculative_tokens,
        'use_cache': use_cache,
        'max_new_tokens': max_new_tokens,
        'temperature': temperature
    }
    
    # Main content area
    st.header("🎯 Real-Time Text Generation")
    
    # Display real-time text boxes
    display_real_time_text()
    
    # Single generation button
    if st.button("🚀 Start Generation", type="primary", use_container_width=True):
        # Reset text
        st.session_state.speculative_text = prompt
        st.session_state.target_text = prompt
        st.session_state.token_steps = []
        
        # Run both generations in parallel
        with st.spinner("Running both models..."):
            # Create enhanced decoder for speculative generation
            EnhancedDecoder = create_enhanced_speculative_decoder()
            enhanced_decoder = EnhancedDecoder(
                draft_model_name=config['draft_model'],
                target_model_name=config['target_model'],
                max_speculative_tokens=config['max_speculative_tokens'],
                use_cache=config['use_cache']
            )
            
            # Run speculative generation
            speculative_result = enhanced_decoder.speculative_decode(prompt, max_new_tokens, temperature)
            
            # Run target model generation
            target_result = run_target_model_generation(prompt, config)
            
            if speculative_result and target_result:
                # Create proper results history entry
                history_entry = {
                    'timestamp': time.time(),
                    'config': config,
                    'speculative_acceptance_rate': speculative_result['acceptance_rate'],
                    'speculative_tokens_per_second': speculative_result['tokens_per_second'],
                    'speculative_memory_usage_mb': speculative_result['memory_usage_mb'],
                    'speculative_generation_time': speculative_result['generation_time'],
                    'target_tokens_per_second': target_result['tokens_per_second'],
                    'target_memory_usage_mb': target_result['memory_usage_mb'],
                    'target_generation_time': target_result['generation_time'],
                    'tokens_per_second': speculative_result['tokens_per_second'],
                    'acceptance_rate': speculative_result['acceptance_rate'],
                    'memory_usage_mb': speculative_result['memory_usage_mb'],
                    'generation_time': speculative_result['generation_time']
                }
                st.session_state.results_history.append(history_entry)
                st.success("Generation completed!")
    
    # Display real-time metrics
    display_real_time_metrics()
    
    # Display token steps
    display_token_steps()
    
    # Performance comparison
    if st.session_state.speculative_metrics and st.session_state.target_metrics:
        st.header("⚡ Performance Comparison")
        
        speculative_metrics = st.session_state.speculative_metrics
        target_metrics = st.session_state.target_metrics
        
        # Calculate speedup
        speedup = target_metrics['generation_time'] / speculative_metrics['generation_time']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Speedup", f"{speedup:.2f}x", delta=f"{((speedup-1)*100):.1f}%")
        
        with col2:
            time_saved = target_metrics['generation_time'] - speculative_metrics['generation_time']
            st.metric("Time Saved", f"{time_saved:.3f}s")
        
        with col3:
            memory_overhead = speculative_metrics['memory_usage_mb'] - target_metrics['memory_usage_mb']
            st.metric("Memory Overhead", f"{memory_overhead:.1f} MB")
        
        # Create comparison chart
        comparison_chart = create_speedup_comparison_chart(speculative_metrics, target_metrics)
        st.plotly_chart(comparison_chart, use_container_width=True)
    
    # Performance charts
    st.header("📈 Performance Analysis")
    
    if st.session_state.results_history:
        # Performance over time
        st.subheader("Performance Metrics Over Time")
        perf_chart = create_performance_chart(st.session_state.results_history)
        st.plotly_chart(perf_chart, use_container_width=True)
        
        # Results table
        st.subheader("Detailed Results")
        df = pd.DataFrame(st.session_state.results_history)
        if not df.empty:
            display_columns = ['speculative_acceptance_rate', 'speculative_tokens_per_second', 
                             'speculative_memory_usage_mb', 'speculative_generation_time']
            available_columns = [col for col in display_columns if col in df.columns]
            if available_columns:
                st.dataframe(df[available_columns], use_container_width=True)
    
    # Information section
    st.header("ℹ️ About Speculative Decoding")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **What is Speculative Decoding?**
        
        Speculative decoding is a technique that uses a smaller "draft" model to predict tokens that are then verified by a larger "target" model. This can significantly speed up text generation.
        
        **How it works:**
        1. Draft model generates multiple tokens quickly
        2. Target model verifies each token
        3. Accepted tokens are kept, rejected ones are replaced
        4. Process continues until completion
        """)
    
    with col2:
        st.markdown("""
        **Key Benefits:**
        - ⚡ Faster generation with high acceptance rates
        - 🎯 Maintains quality of larger model
        - 💾 Memory efficient with caching
        - 🔧 Tunable parameters for optimization
        
        **Best Practices:**
        - Use smaller draft models for speed
        - Monitor acceptance rates
        - Balance speculative tokens vs. accuracy
        - Cache model outputs for efficiency
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        Built with ❤️ using Streamlit and PyTorch<br>
        For AI Engineering interviews and POCs
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main() 