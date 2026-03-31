/**
 * SupeRAG Splash Particles Effect
 * Efeito de partículas animadas para splash screen
 * 
 * Usage:
 *   initSplashParticles({ 
 *     durationMs: 3000,    // Duração do splash
 *     particleCount: 100,  // Número de partículas
 *     showConnections: true // Mostrar linhas entre partículas
 *   });
 */
(function() {
    function initSplashParticles(opts) {
        opts = opts || {};
        
        const durationMs = typeof opts.durationMs === 'number' ? opts.durationMs : 3000;
        const particleCount = typeof opts.particleCount === 'number' ? opts.particleCount : 100;
        const showConnections = opts.showConnections !== false;
        const connectionDistance = opts.connectionDistance || 120;
        
        const splash = document.getElementById('splash-screen') || document.getElementById('adexSplash');
        const canvas = document.getElementById('splash-canvas') || document.getElementById('splashCanvas');
        const mainContent = document.getElementById('main-content');
        
        if (!splash || !canvas) {
            console.warn('Splash elements not found');
            return;
        }

        const ctx = canvas.getContext('2d');
        let particles = [];
        let animationId = null;
        
        const colors = [
            'rgba(41, 167, 255, 0.8)',
            'rgba(41, 167, 255, 0.5)',
            'rgba(41, 167, 255, 0.3)',
            'rgba(255, 255, 255, 0.6)',
            'rgba(255, 255, 255, 0.3)'
        ];

        function resize() {
            canvas.width = window.innerWidth;
            canvas.height = window.innerHeight;
        }
        
        window.addEventListener('resize', resize);
        resize();

        function createParticles() {
            particles = [];
            for (let i = 0; i < particleCount; i++) {
                particles.push({
                    x: Math.random() * canvas.width,
                    y: Math.random() * canvas.height,
                    r: 1 + Math.random() * 3,
                    vx: (Math.random() - 0.5) * 0.8,
                    vy: (Math.random() - 0.5) * 0.8,
                    c: colors[Math.floor(Math.random() * colors.length)],
                    pulse: Math.random() * Math.PI * 2,
                    pulseSpeed: 0.01 + Math.random() * 0.03
                });
            }
        }

        function drawConnections() {
            if (!showConnections) return;
            
            ctx.strokeStyle = 'rgba(41, 167, 255, 0.05)';
            ctx.lineWidth = 1;
            
            for (let i = 0; i < particles.length; i++) {
                for (let j = i + 1; j < particles.length; j++) {
                    const dx = particles[i].x - particles[j].x;
                    const dy = particles[i].y - particles[j].y;
                    const dist = Math.sqrt(dx * dx + dy * dy);
                    
                    if (dist < connectionDistance) {
                        const opacity = 1 - (dist / connectionDistance);
                        ctx.strokeStyle = `rgba(41, 167, 255, ${opacity * 0.1})`;
                        ctx.beginPath();
                        ctx.moveTo(particles[i].x, particles[i].y);
                        ctx.lineTo(particles[j].x, particles[j].y);
                        ctx.stroke();
                    }
                }
            }
        }

        function draw() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            
            // Draw connections first (behind particles)
            drawConnections();
            
            // Draw and update particles
            for (let p of particles) {
                // Update position
                p.x += p.vx;
                p.y += p.vy;
                p.pulse += p.pulseSpeed;
                
                // Wrap around screen
                if (p.x < 0) p.x = canvas.width;
                if (p.x > canvas.width) p.x = 0;
                if (p.y < 0) p.y = canvas.height;
                if (p.y > canvas.height) p.y = 0;
                
                // Calculate pulse size
                const pulseSize = p.r + Math.sin(p.pulse) * 0.5;
                
                // Draw glow
                const gradient = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, pulseSize * 3);
                gradient.addColorStop(0, p.c);
                gradient.addColorStop(1, 'rgba(41, 167, 255, 0)');
                
                ctx.beginPath();
                ctx.arc(p.x, p.y, pulseSize * 3, 0, Math.PI * 2);
                ctx.fillStyle = gradient;
                ctx.fill();
                
                // Draw particle
                ctx.beginPath();
                ctx.arc(p.x, p.y, pulseSize, 0, Math.PI * 2);
                ctx.fillStyle = p.c;
                ctx.fill();
            }
            
            animationId = requestAnimationFrame(draw);
        }

        function hideSplash() {
            splash.classList.add('hide');
            
            if (mainContent) {
                mainContent.classList.remove('hidden');
            }
            
            setTimeout(() => {
                splash.style.display = 'none';
                
                // Cleanup
                if (animationId) {
                    cancelAnimationFrame(animationId);
                }
                window.removeEventListener('resize', resize);
            }, 800);
        }

        // Initialize
        createParticles();
        draw();

        // Schedule hide
        setTimeout(hideSplash, durationMs);

        // Return control object
        return {
            hide: hideSplash,
            destroy: function() {
                if (animationId) {
                    cancelAnimationFrame(animationId);
                }
                window.removeEventListener('resize', resize);
            }
        };
    }

    // Export to window
    window.initSplashParticles = initSplashParticles;
    
    // Auto-init if splash elements exist on DOM ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', function() {
            const splash = document.getElementById('splash-screen') || document.getElementById('adexSplash');
            const canvas = document.getElementById('splash-canvas') || document.getElementById('splashCanvas');
            if (splash && canvas) {
                initSplashParticles({ durationMs: 2500 });
            }
        });
    }
})();
