using PhaseSkate

source = raw"""
function normal((; mu, sigma), (; y))
    lp = normal_lpdf(mu, 0.0, 10.0) + exponential_lpdf(sigma, 1.0)
    for i in eachindex(y)
        lp += normal_lpdf(y[i], mu, sigma)
    end
    return lp
end
build(data) = Model(normal, (mu = Reals(), sigma = Positive()), data)
"""

exe = compile(source, (; y = [0.0]))
println("Binary at: $exe")
